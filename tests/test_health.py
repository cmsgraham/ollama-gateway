"""Derived states: every rule fires on the numbers it names, and nothing else."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import health  # noqa: E402


def gpu(**kw):
    g = {"index": 0, "used": 18000, "total": 24576, "util": 40, "temp": 60, "throttle_reasons": []}
    g.update(kw)
    return g


def test_gpu_state_ladder():
    assert health.gpu_state(None) == "offline"
    assert health.gpu_state(gpu(util=None)) == "offline"
    assert health.gpu_state(gpu(throttle_reasons=["power_cap"])) == "active"      # normal boost limit
    assert health.gpu_state(gpu(throttle_reasons=["hw_thermal"])) == "throttled"
    assert health.gpu_state(gpu(util=97)) == "saturated"
    assert health.gpu_state(gpu(util=40)) == "active"
    assert health.gpu_state(gpu(util=0)) == "allocated"                            # no history: momentary
    assert health.gpu_state(gpu(util=0), idle_alloc_ratio=0.95) == "allocated"
    assert health.gpu_state(gpu(util=0), idle_alloc_ratio=0.2) == "idle"           # it was busy recently
    assert health.gpu_state(gpu(util=0, used=100)) == "idle"


def stats(**req):
    base = {"total": 20, "ok": 20, "failed": 0, "aborted": 0, "fallback": 0, "capped": 0, "empty": 0}
    base.update(req)
    return {"requests": base}


def test_healthy_when_nothing_fires():
    h = health.health(stats(), [gpu()], [], [{"gpu": 0, "idle_alloc_ratio": 0.0}])
    assert h == {"state": "healthy", "reasons": []}


def test_rules_and_severity_ordering():
    inflight = [{"phase": "queued"}] * 3 + [{"phase": "running"}]
    h = health.health(stats(failed=2, aborted=1, fallback=3, capped=3),
                      [gpu(temp=81, throttle_reasons=["power_cap", "sw_thermal"]),
                       gpu(index=1, util=0, used=20000, temp=50)],
                      inflight,
                      [{"gpu": 1, "idle_alloc_ratio": 1.0}],
                      backend_ok=False,
                      stats1h=stats(total=40, empty=5))
    assert h["state"] == "critical"
    rules = [r["rule"] for r in h["reasons"]]
    assert rules[:2] == ["backend_unavailable", "request_failures"]      # critical first
    assert set(rules) == {"backend_unavailable", "request_failures", "fallback_spike", "capped_turns",
                          "queue", "gpu_thermal", "gpu_throttle", "idle_allocation", "empty_replies"}
    by = {r["rule"]: r for r in h["reasons"]}
    assert by["request_failures"]["numbers"] == {"failed": 2, "aborted": 1}
    assert by["queue"]["severity"] == "warning" and by["queue"]["numbers"]["queued"] == 3
    assert by["gpu_throttle"]["numbers"]["reasons"] == ["sw_thermal"]     # power_cap is not a fault
    assert by["idle_allocation"]["page"] == "gpus" and "15 of the last 15 min" in by["idle_allocation"]["message"]
    assert by["empty_replies"]["message"].startswith("12%")


def test_degraded_is_one_warning():
    h = health.health(stats(failed=1), [gpu()], [], [])
    assert h["state"] == "degraded" and h["reasons"][0]["severity"] == "warning"
    h = health.health(stats(), [gpu(temp=90)], [], [])
    assert h["state"] == "critical" and h["reasons"][0]["rule"] == "gpu_thermal"
    h = health.health(stats(), [gpu()], [{"phase": "queued"}] * 6, [])
    assert h["state"] == "critical" and h["reasons"][0]["rule"] == "queue"


def test_gpu_insights_fire_on_ratios():
    summ = [{"gpu": 0, "samples": 180, "idle_alloc_ratio": 0.8, "used_avg": 18000, "saturated_ratio": 0.0,
             "hot_ratio": 0.0, "temp_max": 70, "throttled_ratio": 0.0, "power_idle_ratio": 0.0},
            {"gpu": 1, "samples": 180, "idle_alloc_ratio": 0.0, "used_avg": 100, "saturated_ratio": 0.3,
             "hot_ratio": 0.2, "temp_max": 89, "throttled_ratio": 0.05, "power_idle_ratio": 0.5,
             "avg_power": 200, "plimit": 250},
            {"gpu": 2, "samples": 0}]
    ins = health.gpu_insights(summ, "the last hour")
    rules = [(i["gpu"], i["rule"]) for i in ins]
    assert rules == [(0, "idle_allocation"), (1, "sustained_saturation"), (1, "thermal_risk"),
                     (1, "throttling"), (1, "inefficient_power")]
    assert "17.6 GiB" in ins[0]["message"] and "80%" in ins[0]["message"] and "12 of 15 min" in ins[0]["message"]
    assert ins[2]["severity"] == "critical" and ins[2]["numbers"]["temp_max"] == 89


def test_model_capacity_and_recommendations():
    models = [{"name": "big", "state": "loaded", "residency_s": 7200, "loaded": {"vram": 18 * 2**30},
               "range": {"req": 1}},
              {"name": "busy", "state": "loaded", "residency_s": 7200, "loaded": {"vram": 6 * 2**30},
               "range": {"req": 40}},
              {"name": "fresh", "state": "loaded", "residency_s": 60, "loaded": {"vram": 6 * 2**30}, "range": {"req": 0}},
              {"name": "off", "state": "unloaded", "residency_s": None, "range": {"req": 0}}]
    mi = health.model_insights(models, "the last hour")
    assert [m["entity_id"] for m in mi] == ["big"] and "2.0 h" in mi[0]["message"] and "18.0 GB" in mi[0]["message"]
    ci = health.capacity_insights({"queue_ms": {"p95": 8000}, "queued_share": 0.5},
                                  [{"gpu": 0, "active_ratio": 0.9}], "the last hour")
    assert ci and ci[0]["rule"] == "under_sized_capacity" and "50%" in ci[0]["message"]
    assert health.capacity_insights({"queue_ms": {"p95": 8000}, "queued_share": 0.1}, [], "x") == []
    recs = health.recommendations(mi + ci + [{"rule": "capped_turns", "severity": "warning", "message": "m",
                                              "numbers": {"capped": 5}}, {"rule": "nothing", "message": "n"}])
    assert [r["rule"] for r in recs] == ["over_provisioned", "under_sized_capacity", "capped_turns"]
    assert all(r["recommendation"] for r in recs)
