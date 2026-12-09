"""Tests for the GPU orchestrator view + controls (orchestrator.py)."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import orchestrator as O


NOW = 1_793_000_000.0


def _arb(leases=None, cards=None, gate=None, waiting=0):
    return {"leases": leases or [], "cards": cards or [], "gate": gate,
            "waiting_ollama_loads": waiting, "counters": {}}


def test_classify_lease_and_request():
    reg = O.default_registry()
    assert O._match_lease(reg, "voicestudio") == "voicelab"
    assert O._match_lease(reg, "whoever") == "other"
    # a tagged request is pipeline; an embedding is rag; a bare chat is other
    assert O._match_request(reg, {"requested": "qwen3.8:27b", "task_id": "TASK-1.2"}) == "pipeline"
    assert O._match_request(reg, {"requested": "qwen3-embedding:0.6b"}) == "rag"
    assert O._match_request(reg, {"requested": "qwen3.8:27b"}) == "other"


def test_voice_running_pipeline_yielded():
    reg = O.default_registry()
    lease = {"id": "a1", "client": "voicestudio", "gpu": 1, "mb": 12000, "used_mb": 12000,
             "state": "held", "granted_at": NOW - 100, "age_s": 100, "purpose": "TTS",
             "revoke_requested": False, "revoke_reason": None}
    recent = [{"requested": "qwen3.8:27b", "task_id": "TASK-16.40", "ts": NOW - 5}]
    st = O.build_status(reg, _arb(leases=[lease]), loaded=[{"name": "qwen3.8:27b"}],
                        recent=recent, inflight=[], events=[], mode={"mode": "manual"}, now=NOW)
    wl = {w["id"]: w for w in st["workloads"]}
    assert wl["voicelab"]["state"] == "running"
    assert wl["voicelab"]["mb"] == 12000 and wl["voicelab"]["gpus"] == [1]
    # pipeline has a live tagged request -> running
    assert wl["pipeline"]["state"] == "running"


def test_yielding_state_and_waiting():
    reg = O.default_registry()
    lease = {"id": "a1", "client": "voicestudio", "gpu": 1, "mb": 12000, "state": "held",
             "granted_at": NOW - 50, "revoke_requested": True,
             "revoke_reason": "Ollama needs GPU 1 for qwen3-coder-next:80b"}
    gate = {"kind": "ollama", "model": "qwen3-coder-next:80b", "held_s": 30}
    st = O.build_status(reg, _arb(leases=[lease], gate=gate, waiting=1), loaded=[],
                        recent=[], inflight=[], events=[], mode={"mode": "auto"}, now=NOW)
    wl = {w["id"]: w for w in st["workloads"]}
    assert wl["voicelab"]["state"] == "yielding"
    kinds = {w["kind"] for w in st["waiting"]}
    assert {"load", "queue", "yield"} <= kinds


def test_recent_events_filtered_and_sorted():
    reg = O.default_registry()
    events = [
        {"ts": NOW - 300, "type": "model.loaded", "message": "x"},          # not gpu.*
        {"ts": NOW - 10, "type": "gpu.lease_granted", "severity": "info", "message": "a"},
        {"ts": NOW - 5, "type": "gpu.lease_loaded", "severity": "info", "message": "b"},
    ]
    st = O.build_status(reg, _arb(), loaded=[], recent=[], inflight=[], events=events,
                        mode={"mode": "auto"}, now=NOW)
    assert [e["type"] for e in st["recent_events"]] == ["lease_loaded", "lease_granted"]
    assert st["recent_events"][0]["rel"] == "5s ago"


def test_off_vs_idle():
    reg = O.default_registry()
    st = O.build_status(reg, _arb(), loaded=[], recent=[], inflight=[], events=[],
                        mode={"mode": "auto"}, now=NOW)
    wl = {w["id"]: w for w in st["workloads"]}
    assert wl["voicelab"]["state"] == "off"      # no lease, no work
    assert wl["pipeline"]["state"] == "idle"     # pipeline shows idle even when quiet


def test_controls_mode_persist(tmp_path):
    p = tmp_path / "orch-mode.json"
    emitted = []
    cfg = {"state_path": str(p), "emit": lambda *a: emitted.append(a),
           "pause_cmd": "true", "resume_cmd": "true",
           "voice_start_cmd": "true", "voice_stop_cmd": "true"}
    c = O.Controls(cfg)
    assert c.status()["mode"] == "auto"
    r = c.voice_mode(by="test")
    assert r["ok"] and c.status()["target"] == "voicelab"
    # persisted + reloaded
    c2 = O.Controls(cfg)
    assert c2.status()["target"] == "voicelab" and c2.status()["mode"] == "manual"
    r = c.set_auto(by="test")
    assert c.status()["mode"] == "auto"
    assert emitted  # events were emitted


def test_controls_failure_surfaces():
    cfg = {"state_path": None, "pause_cmd": "false", "voice_start_cmd": "true"}
    c = O.Controls(cfg)
    r = c.voice_mode()
    assert r["ok"] is False  # pause failed -> overall not ok
    assert any(not s.get("pause_pipeline", True) for s in r["steps"])


def test_run_named_unknown():
    c = O.Controls({"state_path": None})
    assert c.run_named("bogus")["ok"] is False


def test_image_mode_pauses_releases_voice_and_starts_comfyui(tmp_path):
    """2026-11-01: ComfyUI leases both cards, so Image mode pauses the pipeline AND releases
    voice before it starts; Pipeline mode releases ComfyUI too."""
    log = tmp_path / "order"
    cmd = lambda name: f"echo {name} >> {log}"
    c = O.Controls({"state_path": None, "pause_cmd": cmd("pause"), "resume_cmd": cmd("resume"),
                    "voice_stop_cmd": cmd("stop_voice"), "image_start_cmd": cmd("start_image"),
                    "image_stop_cmd": cmd("stop_image")})
    r = c.image_mode(by="test")
    assert r["ok"] and c.status()["target"] == "image"
    assert log.read_text().split() == ["pause", "stop_voice", "start_image"]
    log.unlink()
    assert c.pipeline_mode(by="test")["ok"]
    assert log.read_text().split() == ["stop_voice", "stop_image", "resume"]


def test_a_comfyui_lease_is_the_image_workload():
    reg = O.default_registry()
    assert O._match_lease(reg, "comfyui") == "image"
    view = O.build_status(reg, _arb(leases=[{"id": "L1", "client": "comfyui", "gpu": 0, "mb": 22000,
                                             "state": "held"}]), [], [], [], [], {"mode": "manual"},
                          now=NOW)
    image = next(w for w in view["workloads"] if w["id"] == "image")
    assert image["state"] == "running" and image["gpus"] == [0]


# --- 2026-12-08: Voice mode vs a running ComfyUI ------------------------------------------
def _voice_controls(tmp_path, jobs):
    log = tmp_path / "log"
    cmd = lambda name: f"echo {name} >> {log}"
    c = O.Controls({"state_path": None, "pause_cmd": cmd("pause"), "voice_start_cmd": cmd("voice"),
                    "image_stop_cmd": cmd("stop_image"), "image_jobs": lambda: dict(jobs)})
    return c, log


def test_voice_mode_refused_while_an_image_job_runs(tmp_path):
    c, log = _voice_controls(tmp_path, {"http://127.0.0.1:8188/queue": 1, "http://127.0.0.1:8189/queue": 0})
    r = c.voice_mode(by="t")
    assert r["ok"] is False and "8188" in r["refused"]
    assert not log.exists()                       # nothing stopped, nothing paused
    assert c.status()["last"]["refused"] and c.status()["busy"] is None


def test_voice_mode_stops_an_idle_comfyui_first(tmp_path):
    c, log = _voice_controls(tmp_path, {"http://127.0.0.1:8188/queue": 0})
    r = c.voice_mode(by="t")
    assert r["ok"] is True
    assert log.read_text().split() == ["stop_image", "pause", "voice"]


def test_voice_mode_without_comfyui_does_not_stop_it(tmp_path):
    c, log = _voice_controls(tmp_path, {})
    assert c.voice_mode(by="t")["ok"] is True
    assert log.read_text().split() == ["pause", "voice"]
