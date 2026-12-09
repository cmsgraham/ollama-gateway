"""GPU orchestrator: a named, controllable face on the lease arbiter (2026-10-27).

The arbiter (gpulease.py) already decides who gets the cards — it grants leases, evicts
idle Ollama models, and asks leases to yield. What it does NOT do is tell a human, at a
glance, *what is running, what is waiting, what is ending*, or give them a switch. This
module is that face. It adds nothing to the admission logic; it classifies the arbiter's
own state + the gateway's request log into named WORKLOADS, and offers a MODE (auto =
let the arbiter mediate; manual = one-click Voice/Pipeline presets that pause/resume the
agent-ci loop and seat/evict voice).

Design:
- `build_status(...)` is PURE (arbiter status + loaded models + recent requests + events
  + mode -> a view dict). Testable without a GPU: `python3 -m pytest tests/test_orchestrator.py -q`.
- `Controls` is the only side-effecting part. Every effect is a configured command
  (pause/resume a project's loop, start/stop voice); nothing is hardcoded to a path.
- Mode is persisted next to the other gateway control state so it survives a restart.

A workload is matched, in order, by: a lease `client` (voice), a request's `task_id`/
`run_id` (a project pipeline), or a model-name rule (embeddings -> rag). First match wins;
anything unmatched is "other".
"""
from __future__ import annotations

import json
import os
import subprocess
import urllib.request
import threading
import time

ACTIVE_REQUEST_S = 90        # a logged request newer than this counts as live ollama work
RECENT_EVENTS = 12


# --- the registry: order matters, first match wins -------------------------------------
# Each workload: id, label, priority (higher wins an auto tie), and match rules. `project`
# names the agent-ci project a manual switch pauses/resumes (filled from config at runtime).
def default_registry():
    return [
        {"id": "voicelab", "label": "Voice lab", "priority": 50, "kind": "lease",
         "lease_clients": ["voicestudio"], "controllable": True},
        # ComfyUI holds a session lease on each card it uses (~/comfyui/comfy_supervisor.py)
        {"id": "image", "label": "Image (ComfyUI)", "priority": 45, "kind": "lease",
         "lease_clients": ["comfyui"], "controllable": True},
        {"id": "pipeline", "label": "fxplat pipeline", "priority": 40, "kind": "ollama",
         "by_task": True, "models": [], "controllable": True, "project": None},
        {"id": "rag", "label": "History RAG", "priority": 10, "kind": "ollama",
         "models": ["embed"], "controllable": False},
        {"id": "other", "label": "Other", "priority": 0, "kind": "ollama",
         "models": [], "controllable": False},
    ]


def _match_lease(reg, client):
    for w in reg:
        if w.get("kind") == "lease" and client in (w.get("lease_clients") or []):
            return w["id"]
    return "other"


def _match_request(reg, req):
    """Classify one logged/inflight request. Tagged (task_id/run_id) -> the by_task
    workload; an embedding model -> rag; otherwise the first model-rule hit, else other."""
    model = (req.get("requested") or req.get("model") or "").lower()
    tagged = bool(req.get("task_id") or req.get("run_id"))
    for w in reg:
        if w.get("kind") != "ollama":
            continue
        if w.get("by_task") and tagged:
            return w["id"]
        for frag in (w.get("models") or []):
            if frag.lower() in model:
                return w["id"]
    return "other"


def _rel(ts, now):
    if not ts:
        return ""
    d = max(0, int(now - ts))
    if d < 60:
        return f"{d}s ago"
    if d < 3600:
        return f"{d // 60}m ago"
    return f"{d // 3600}h ago"


def build_status(reg, arb_status, loaded, recent, inflight, events, mode, now=None):
    """Pure view builder. Returns {mode, cards, workloads[], waiting[], recent_events[]}.

    - cards: per-GPU occupancy straight from the arbiter.
    - workloads: each known workload with its leases (held/loading), live ollama work
      (a request seen in the last ACTIVE_REQUEST_S, or anything inflight), and a derived
      state: running / yielding / idle / off.
    - waiting: ollama loads the arbiter is holding, and leases it has asked to yield.
    - recent_events: the arbiter's own gpu.* events, newest first, labelled by workload.
    """
    now = now or time.time()
    reg_by_id = {w["id"]: w for w in reg}
    leases = arb_status.get("leases", []) or []
    cards = arb_status.get("cards", []) or []
    gate = arb_status.get("gate")

    # bucket leases and live requests by workload
    buckets = {w["id"]: {"id": w["id"], "label": w["label"], "priority": w.get("priority", 0),
                         "controllable": bool(w.get("controllable")), "leases": [], "ollama": [],
                         "gpus": set()} for w in reg}

    for l in leases:
        wid = _match_lease(reg, l.get("client", ""))
        b = buckets.setdefault(wid, buckets["other"])
        b["leases"].append({"id": l.get("id"), "gpu": l.get("gpu"), "mb": l.get("mb"),
                            "used_mb": l.get("used_mb"), "state": l.get("state"),
                            "since": l.get("granted_at") or l.get("requested_at"),
                            "age_s": l.get("age_s"), "purpose": l.get("purpose"),
                            "yielding": bool(l.get("revoke_requested")),
                            "revoke_reason": l.get("revoke_reason")})
        if l.get("gpu") is not None:
            b["gpus"].add(l["gpu"])

    # live ollama work: inflight first, then recent requests within the window
    seen = []
    for r in (inflight or []):
        seen.append({**r, "_live": True})
    for r in (recent or []):
        if (now - (r.get("ts") or 0)) <= ACTIVE_REQUEST_S:
            seen.append(r)
    for r in seen:
        wid = _match_request(reg, r)
        b = buckets.setdefault(wid, buckets["other"])
        b["ollama"].append({"model": r.get("requested") or r.get("model"),
                            "task_id": r.get("task_id"), "run_id": r.get("run_id"),
                            "ts": r.get("ts"), "live": bool(r.get("_live")),
                            "rel": _rel(r.get("ts"), now)})

    # a model the gateway shows loaded but with no live request = idle-resident on its card
    loaded_names = [m.get("name") for m in (loaded or [])]

    workloads = []
    for w in reg:
        b = buckets[w["id"]]
        held = [l for l in b["leases"] if l["state"] in ("held", "loading")]
        yielding = any(l["yielding"] for l in held)
        live_ollama = [o for o in b["ollama"] if o["live"] or (o["ts"] and now - o["ts"] <= ACTIVE_REQUEST_S)]
        if held and yielding:
            state = "yielding"
        elif held or live_ollama:
            state = "running"
        elif b["ollama"] or (w["id"] == "pipeline"):
            state = "idle"
        else:
            state = "off"
        workloads.append({
            "id": w["id"], "label": w["label"], "priority": w.get("priority", 0),
            "kind": w.get("kind"), "controllable": bool(w.get("controllable")),
            "state": state,
            "gpus": sorted(b["gpus"]),
            "leases": held,
            "mb": sum(int(l.get("mb") or 0) for l in held),
            "ollama": sorted(b["ollama"], key=lambda o: -(o["ts"] or 0))[:5],
            "last": (max((o["ts"] for o in b["ollama"] if o["ts"]), default=None)),
        })

    # waiting / ending
    waiting = []
    if gate and gate.get("kind") == "ollama":
        waiting.append({"kind": "load", "what": gate.get("model"),
                        "label": _match_request(reg, {"requested": gate.get("model")}),
                        "held_s": gate.get("held_s"), "detail": "holding the load gate"})
    nwait = arb_status.get("waiting_ollama_loads") or 0
    if nwait:
        waiting.append({"kind": "queue", "what": f"{nwait} Ollama load(s)",
                        "detail": "waiting for the card / gate"})
    for l in leases:
        if l.get("revoke_requested"):
            waiting.append({"kind": "yield", "what": l.get("client"),
                            "detail": l.get("revoke_reason") or "asked to release when idle"})

    # recent events (the arbiter's own gpu.* stream)
    evs = [e for e in (events or []) if str(e.get("type", "")).startswith("gpu")]
    evs = sorted(evs, key=lambda e: -(e.get("ts") or 0))[:RECENT_EVENTS]
    recent_events = [{"ts": e.get("ts"), "rel": _rel(e.get("ts"), now),
                      "type": e.get("type", "").replace("gpu.", ""),
                      "severity": e.get("severity", "info"), "message": e.get("message")}
                     for e in evs]

    return {"mode": dict(mode), "cards": cards, "gate": gate,
            "workloads": workloads, "waiting": waiting, "recent_events": recent_events,
            "loaded": loaded_names, "ts": now}


# --- mode state (persisted) + controls (side effects) ----------------------------------
class Controls:
    """Mode persistence + the manual presets. All effects are configured commands so this
    module owns no paths. `cfg` is a dict (see gateway wiring):
        state_path: where to persist the mode
        pause_cmd / resume_cmd: shell commands to STOP / resume the pipeline loop
        voice_start_cmd / voice_stop_cmd: shell commands to seat / release voice
        emit: callable(type, message, severity, meta) for the event stream
    """
    def __init__(self, cfg):
        self.cfg = cfg
        self._lock = threading.Lock()
        self.mode = {"mode": "auto", "target": None, "since": time.time(), "by": None}
        self._busy = None     # "voicelab" | "pipeline" while a switch runs
        self._last = None      # the last switch's result (steps + ok)
        self._load()

    def _load(self):
        p = self.cfg.get("state_path")
        if p and os.path.exists(p):
            try:
                with open(p) as f:
                    saved = json.load(f)
                if isinstance(saved, dict) and saved.get("mode") in ("auto", "manual"):
                    self.mode.update(saved)
            except Exception:
                pass

    def _save(self):
        p = self.cfg.get("state_path")
        if not p:
            return
        try:
            tmp = p + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self.mode, f)
            os.replace(tmp, p)
        except Exception:
            pass

    def _emit(self, type, message, severity="info", **meta):
        fn = self.cfg.get("emit")
        if fn:
            try:
                fn(type, message, severity, meta)
            except Exception:
                pass

    @staticmethod
    def _run(cmd, timeout=120):
        if not cmd:
            return (False, "no command configured")
        try:
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
            out = (r.stdout or "") + (r.stderr or "")
            return (r.returncode == 0, out.strip()[-500:])
        except subprocess.TimeoutExpired:
            return (False, "timed out")
        except Exception as e:
            return (False, str(e))

    def status(self):
        with self._lock:
            return {**self.mode, "busy": self._busy, "last": self._last}

    def set_auto(self, by=None):
        with self._lock:
            self.mode = {"mode": "auto", "target": None, "since": time.time(), "by": by}
            self._save()
        self._emit("orch.mode", "orchestrator set to AUTO — the arbiter mediates the cards", by=by)
        return {"ok": True, "mode": self.status()}

    def image_jobs(self):
        """{queue url: jobs running + pending} for every ComfyUI that answers (a stopped one is
        absent). The URLs come from cfg 'image_queue_urls' (none = no image workload); cfg 'image_jobs'
        (a callable) replaces the HTTP probe in tests."""
        fn = self.cfg.get("image_jobs")
        if fn:
            return fn()
        out = {}
        for url in self.cfg.get("image_queue_urls") or ():
            try:
                with urllib.request.urlopen(url, timeout=4) as r:
                    q = json.load(r)
                out[url] = len(q.get("queue_running") or []) + len(q.get("queue_pending") or [])
            except Exception:
                pass
        return out

    def voice_blocker(self):
        """Why Voice mode must not run now, or None. ComfyUI holds both cards while it runs, so
        voice needs it stopped — but never under a running or queued image job (2026-12-08)."""
        busy = {u: n for u, n in self.image_jobs().items() if n > 0}
        if busy:
            return ("image jobs running or queued: "
                    + ", ".join(f"{u.rsplit('/', 1)[0]} ({n})" for u, n in busy.items())
                    + "; let them finish (or cancel them) and ask again")
        return None

    def voice_mode(self, by=None):
        """Manual Voice mode: refuse while an image job runs; otherwise stop an idle ComfyUI
        (it holds both cards), pause the pipeline loop, then seat voice (voice_start_cmd is a
        retry wrapper — pausing doesn't free GPU until the in-flight step idles)."""
        blocker = self.voice_blocker()
        if blocker:
            with self._lock:
                self._last = {"action": "voice_mode", "ok": False, "refused": blocker, "steps": [],
                              "at": time.time()}
            self._emit("orch.mode", f"VOICE mode refused: {blocker}", "warning", by=by)
            return {"ok": False, "refused": blocker, "mode": self.status(), "steps": []}
        with self._lock:
            self._busy = "voicelab"
            self.mode = {"mode": "manual", "target": "voicelab", "since": time.time(), "by": by}
            self._save()
        steps = []
        if self.cfg.get("image_stop_cmd") and self.image_jobs():
            oki, oi = self._run(self.cfg.get("image_stop_cmd")); steps.append({"stop_image": oki, "out": oi})
        ok1, o1 = self._run(self.cfg.get("pause_cmd")); steps.append({"pause_pipeline": ok1, "out": o1})
        ok2, o2 = self._run(self.cfg.get("voice_start_cmd"), timeout=200)
        steps.append({"start_voice": ok2, "out": o2})
        ok = all(v for st in steps for k, v in st.items() if k != "out")
        with self._lock:
            self._busy = None
            self._last = {"action": "voice_mode", "ok": ok, "steps": steps, "at": time.time()}
        sev = "info" if ok else "warning"
        self._emit("orch.mode", f"VOICE mode: pipeline paused ({'ok' if ok1 else 'FAILED'}), "
                   f"voice seated ({'ok' if ok2 else 'FAILED'})", sev, by=by)
        return {"ok": ok, "mode": self.status(), "steps": steps}

    def image_mode(self, by=None):
        """Manual Image mode: pause the pipeline loop, release voice, then start ComfyUI.
        ComfyUI leases BOTH cards, so voice cannot share them (image_start_cmd retries until
        the pipeline's in-flight step idles and the leases land)."""
        with self._lock:
            self._busy = "image"
            self.mode = {"mode": "manual", "target": "image", "since": time.time(), "by": by}
            self._save()
        steps = []
        ok1, o1 = self._run(self.cfg.get("pause_cmd")); steps.append({"pause_pipeline": ok1, "out": o1})
        if self.cfg.get("voice_stop_cmd"):
            okv, ov = self._run(self.cfg.get("voice_stop_cmd")); steps.append({"stop_voice": okv, "out": ov})
        ok2, o2 = self._run(self.cfg.get("image_start_cmd"), timeout=1200)
        steps.append({"start_image": ok2, "out": o2})
        ok = ok1 and ok2
        with self._lock:
            self._busy = None
            self._last = {"action": "image_mode", "ok": ok, "steps": steps, "at": time.time()}
        self._emit("orch.mode", f"IMAGE mode: pipeline paused ({'ok' if ok1 else 'FAILED'}), "
                   f"ComfyUI started ({'ok' if ok2 else 'FAILED'})", "info" if ok else "warning", by=by)
        return {"ok": ok, "mode": self.status(), "steps": steps}

    def pipeline_mode(self, by=None):
        """Manual Pipeline mode: release voice and ComfyUI, then resume the pipeline loop."""
        with self._lock:
            self._busy = "pipeline"
            self.mode = {"mode": "manual", "target": "pipeline", "since": time.time(), "by": by}
            self._save()
        steps = []
        ok1, o1 = self._run(self.cfg.get("voice_stop_cmd")); steps.append({"stop_voice": ok1, "out": o1})
        if self.cfg.get("image_stop_cmd"):
            oki, oi = self._run(self.cfg.get("image_stop_cmd")); steps.append({"stop_image": oki, "out": oi})
            ok1 = ok1 and oki
        ok2, o2 = self._run(self.cfg.get("resume_cmd")); steps.append({"resume_pipeline": ok2, "out": o2})
        ok = ok1 and ok2
        with self._lock:
            self._busy = None
            self._last = {"action": "pipeline_mode", "ok": ok, "steps": steps, "at": time.time()}
        sev = "info" if ok else "warning"
        self._emit("orch.mode", f"PIPELINE mode: voice released ({'ok' if ok1 else 'FAILED'}), "
                   f"pipeline resumed ({'ok' if ok2 else 'FAILED'})", sev, by=by)
        return {"ok": ok, "mode": self.status(), "steps": steps}

    def busy(self):
        with self._lock:
            return self._busy

    def run_named(self, name, by=None):
        """Granular one-offs the UI can call without changing mode."""
        cmd = {"pause_pipeline": self.cfg.get("pause_cmd"),
               "resume_pipeline": self.cfg.get("resume_cmd"),
               "load_voice": self.cfg.get("voice_start_cmd"),
               "stop_voice": self.cfg.get("voice_stop_cmd"),
               "stop_image": self.cfg.get("image_stop_cmd")}.get(name)
        if cmd is None:
            return {"ok": False, "error": f"unknown control {name!r}"}
        ok, out = self._run(cmd)
        self._emit("orch.control", f"{name}: {'ok' if ok else 'FAILED'}",
                   "info" if ok else "warning", by=by)
        return {"ok": ok, "out": out}
