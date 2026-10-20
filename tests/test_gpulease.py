"""GPU leases: the gateway arbitrates the cards between Ollama and other programs (2026-10-19).

The incident: the voice lab's PyTorch workers loaded onto a GPU behind Ollama's back while
Ollama could load into the same memory, the pattern (loads at 92-95% VRAM) that preceded
the 2026-10-05 host freeze. No GPU is touched here: the arbiter runs against a fake card
state, and the HTTP tests against a mock Ollama.

    python3 -m pytest tests/test_gpulease.py -q
"""
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import gpulease  # noqa: E402
from test_prefill import _Ollama, _serve, chat, gw, live  # noqa: E402,F401  (fixtures)

TOTAL = 24576          # an RTX 3090, MiB
CAP = int(0.9 * TOTAL)  # 22118


class World:
    """Two cards, Ollama's loaded models and what is generating. Unloading frees the model's
    share on every card it spans; every sample is fresh."""

    def __init__(self, used=(0, 0)):
        self.base = list(used)              # what is not Ollama (e.g. an external process)
        self.models = {}                    # name -> {card: MiB}
        self.busy = set()
        self.warm = set()
        self.unloaded = []
        self.events = []
        self.stored = []
        self.stale = False

    def put(self, name, **cards):
        self.models[name] = {int(k[1:]): v for k, v in cards.items()}

    def gpus(self):
        if self.stale:
            return []
        t = time.time() + 0.01
        return [{"index": i, "total": TOTAL, "sample_t": t,
                 "used": self.base[i] + sum(m.get(i, 0) for m in self.models.values())} for i in (0, 1)]

    def loaded(self):
        return [{"name": n, "vram": sum(c.values()) * 2 ** 20} for n, c in self.models.items()]

    def need_for(self, name):
        known = {"big": {"total_mib": 34000, "cards": 2}, "small": {"total_mib": 5000, "cards": 1},
                 "mid": {"total_mib": 16000, "cards": 2}}
        if name in self.models:
            c = self.models[name]
            return {"total_mib": sum(c.values()), "cards": len(c)}
        return known.get(name)

    def unload(self, name):
        self.unloaded.append(name)
        self.models.pop(name, None)
        return True

    def arb(self, **kw):
        return gpulease.GpuArbiter(
            gpus=self.gpus, loaded=self.loaded, need_for=self.need_for, busy_models=lambda: set(self.busy),
            unload=self.unload, kept_warm=lambda: set(self.warm),
            emit=lambda t, m, s, meta: self.events.append((t, m, s, meta)),
            store=lambda lease, reason, detail: self.stored.append((lease["id"], lease["state"], reason)),
            fresh_sample_wait_s=1, **kw)

    def types(self):
        return [e[0] for e in self.events]


# ------------------------------------------------------------ leases
def test_a_lease_with_room_is_granted_and_holds_the_load_gate():
    w = World()
    a = w.arb()
    l = a.acquire("voicelab", 0, 6500, ttl_s=60, purpose="voxcpm2", wait_s=0)
    assert l["state"] == "loading" and l["gpu"] == 0 and l["mb"] == 6500
    st = a.status()
    assert st["gate"]["kind"] == "lease" and st["gate"]["lease_id"] == l["id"]
    card0 = st["cards"][0]
    assert card0["leased_mb"] == 6500 and card0["outstanding_mb"] == 6500 and card0["budget_mb"] == CAP - 6500
    # confirming the load frees the gate; what it really holds now counts as used
    got = a.renew(l["id"], used_mb=6100, loaded=True)
    assert got["state"] == "held" and a.status()["gate"] is None
    assert "gpu.lease_granted" in w.types() and "gpu.lease_loaded" in w.types()


def test_loads_never_overlap_a_second_lease_waits_for_the_first_to_load():
    w = World()
    a = w.arb()
    first = a.acquire("voicelab", 0, 4000, wait_s=0)
    with pytest.raises(gpulease.GpuBusy) as e:
        a.acquire("other", 1, 2000, wait_s=0.3)
    assert e.value.reason == "load_in_progress"
    threading.Timer(0.3, lambda: a.renew(first["id"], loaded=True)).start()
    second = a.acquire("other", 1, 2000, wait_s=3)
    assert second["state"] == "loading"


def test_the_cap_keeps_ten_percent_headroom_even_when_memory_is_free():
    w = World(used=(17000, 0))
    a = w.arb()
    # 17000 + 6500 = 23500 MiB fits physically in 24576, but it is 95.6% of the card
    with pytest.raises(gpulease.GpuBusy) as e:
        a.acquire("voicelab", 0, 6500, wait_s=0)
    assert e.value.reason == "no_room"
    assert e.value.detail["cap_mb"] == CAP and e.value.detail["budget_mb"] == CAP - 17000
    assert "6500 MB requested" in str(e.value) and "90%" in str(e.value)
    assert w.stored[-1][2] == "refused" and "gpu.lease_refused" in w.types()
    assert a.acquire("voicelab", 1, 6500, wait_s=0)["state"] == "loading"     # the other card has room


def test_room_is_made_by_unloading_idle_ollama_models_cold_ones_first():
    w = World()
    w.put("qwen3.8:27b", c0=13800, c1=13800)      # kept warm for the pipeline
    w.put("gemma3:27b", c0=8400, c1=8400)
    w.warm = {"qwen3.8:27b"}
    a = w.arb()
    l = a.acquire("voicelab", 0, 6500, wait_s=2)
    assert w.unloaded == ["gemma3:27b"]                  # the not-kept-warm one was enough
    assert l["evicted"] == ["gemma3:27b"] and l["state"] == "loading"
    assert "gpu.lease_evicted" in w.types()


def test_a_model_that_is_generating_is_never_unloaded():
    w = World()
    w.put("qwen3.8:27b", c0=20000, c1=20000)
    w.busy = {"qwen3.8:27b"}
    a = w.arb()
    with pytest.raises(gpulease.GpuBusy) as e:
        a.acquire("voicelab", 0, 6500, wait_s=0.5)
    assert w.unloaded == [] and e.value.reason == "no_room"
    assert "qwen3.8:27b" in str(e.value)                 # names what is holding the card


def test_the_lease_is_granted_once_the_generation_ends():
    w = World()
    w.put("qwen3.8:27b", c0=20000, c1=20000)
    w.busy = {"qwen3.8:27b"}
    a = w.arb()
    threading.Timer(0.4, lambda: w.busy.clear()).start()
    l = a.acquire("voicelab", 0, 6500, wait_s=5)
    assert l["state"] == "loading" and w.unloaded == ["qwen3.8:27b"]


def test_an_unrenewed_lease_expires_and_frees_the_gate():
    now = [1000.0]
    w = World()
    a = w.arb(clock=lambda: now[0])
    l = a.acquire("voicelab", 0, 6500, ttl_s=30, wait_s=0)
    a.renew(l["id"], loaded=True)
    now[0] += 29
    assert a.renew(l["id"]) is not None                  # a renew extends it
    now[0] += 31
    a.tick()
    assert a.status()["leases"] == [] and a.renew(l["id"]) is None
    assert ("expired" in [s[2] for s in w.stored]) and "gpu.lease_expired" in w.types()


def test_an_unconfirmed_load_gives_the_gate_back_after_the_load_timeout():
    now = [1000.0]
    w = World()
    a = w.arb(clock=lambda: now[0], load_timeout_s=60)
    l = a.acquire("voicelab", 0, 6500, ttl_s=600, wait_s=0)
    now[0] += 61
    a.tick()
    st = a.status()
    assert st["gate"] is None and st["leases"][0]["state"] == "held" and st["leases"][0]["id"] == l["id"]
    assert "gpu.lease_load_unconfirmed" in w.types()


def test_release_ends_the_lease():
    w = World()
    a = w.arb()
    l = a.acquire("voicelab", 0, 6500, wait_s=0)
    assert a.release(l["id"], "idle unload") and not a.release(l["id"])
    assert a.status()["leases"] == [] and a.status()["gate"] is None
    assert w.stored[-1][2] == "idle unload"


def test_memory_already_resident_is_registered_without_the_gate():
    w = World(used=(6000, 0))
    a = w.arb()
    l = a.acquire("voicelab", 0, 6500, wait_s=0, resident=True)
    assert l["state"] == "held" and a.status()["gate"] is None
    assert a.status()["cards"][0]["outstanding_mb"] == 0


def test_bad_requests_and_an_unknown_gpu_state_are_refused():
    w = World()
    a = w.arb()
    for args in ((None, 0, 100), ("x", 7, 100), ("x", 0, 10), ("x", 0, TOTAL + 1), ("x", "a", 100)):
        with pytest.raises(ValueError):
            a.acquire(*args, wait_s=0)
    w.stale = True
    with pytest.raises(gpulease.GpuBusy) as e:
        a.acquire("x", 0, 1000, wait_s=0)
    assert e.value.reason == "gpu_state_unknown"


# ------------------------------------------------------------ Ollama loads
def test_without_leases_an_ollama_load_only_takes_the_gate():
    w = World()
    a = w.arb()
    t = a.ollama_load("big", wait_s=0)
    assert a.status()["gate"]["kind"] == "ollama"
    with pytest.raises(gpulease.GpuBusy):                # no external load beside it
        a.acquire("voicelab", 0, 1000, wait_s=0.2)
    t.release(); t.release()                             # idempotent
    assert a.status()["gate"] is None
    assert a.acquire("voicelab", 0, 1000, wait_s=0)["state"] == "loading"


def test_an_ollama_load_waits_for_an_external_load_to_finish():
    w = World()
    a = w.arb()
    l = a.acquire("voicelab", 0, 3000, wait_s=0)
    threading.Timer(0.3, lambda: a.renew(l["id"], used_mb=3000, loaded=True)).start()
    t0 = time.time()
    t = a.ollama_load("small", wait_s=5)
    assert time.time() - t0 >= 0.25 and t is not None


def test_the_journal_started_line_releases_an_ollama_load():
    w = World()
    a = w.arb()
    t = a.ollama_load("big", wait_s=0)
    assert a.ollama_started() and a.status()["gate"] is None and t.released
    assert not a.ollama_started()


def test_with_a_lease_an_ollama_load_that_fits_goes_ahead():
    w = World()
    a = w.arb()
    l = a.acquire("voicelab", 0, 6500, wait_s=0)
    a.renew(l["id"], used_mb=6500, loaded=True)
    w.base[0] = 6500                                     # the worker really holds it now
    t = a.ollama_load("mid", wait_s=0)                   # 8000 per card: fits beside the lease
    assert t is not None and w.unloaded == []


def test_with_a_lease_an_ollama_load_that_does_not_fit_is_held_then_refused():
    w = World()
    a = w.arb()
    l = a.acquire("voicelab", 0, 6500, wait_s=0)
    a.renew(l["id"], used_mb=6500, loaded=True)
    w.base[0] = 6500
    seen = {}

    def peek():
        time.sleep(0.4)
        seen["revoke"] = a.status()["leases"][0]["revoke_requested"]
    threading.Thread(target=peek).start()
    with pytest.raises(gpulease.GpuBusy) as e:
        a.ollama_load("big", wait_s=1)                   # 17000 per card: 6500 + 17000 > 22118
    assert e.value.reason == "gpu_leased" and 0 in e.value.detail["short"]
    assert "voicelab 6500 MB on GPU 0" in str(e.value)
    assert seen["revoke"] is True                        # the lease was asked to yield while it waited
    assert a.status()["leases"][0]["revoke_requested"] is False    # and no longer once the load gave up
    assert "gpu.ollama_load_held" in w.types() and "gpu.ollama_load_refused" in w.types()


def test_the_held_ollama_load_proceeds_when_the_lease_is_released():
    w = World()
    a = w.arb()
    l = a.acquire("voicelab", 0, 6500, wait_s=0)
    a.renew(l["id"], used_mb=6500, loaded=True)
    w.base[0] = 6500

    def yield_():
        time.sleep(0.4)
        w.base[0] = 0
        a.release(l["id"], "revoked while idle")
    threading.Thread(target=yield_).start()
    assert a.ollama_load("big", wait_s=5) is not None


def test_an_ollama_load_unloads_other_idle_models_to_fit_beside_a_lease():
    w = World()
    w.put("gemma3:27b", c0=8400, c1=8400)
    a = w.arb()
    l = a.acquire("voicelab", 0, 4000, wait_s=0)
    a.renew(l["id"], used_mb=4000, loaded=True)
    w.base[0] = 4000
    t = a.ollama_load("big", wait_s=3)                   # 8400 + 4000 + 17000 on card 0 > cap until gemma goes
    assert t is not None and w.unloaded == ["gemma3:27b"]


def test_an_aborted_request_stops_waiting():
    w = World()
    a = w.arb()
    a.acquire("voicelab", 0, 3000, wait_s=0)            # holds the gate, never confirms
    with pytest.raises(gpulease.GpuBusy) as e:
        a.ollama_load("small", wait_s=10, aborted=lambda: "client disconnected")
    assert e.value.reason == "aborted"


# ------------------------------------------------------------ the gateway: HTTP API and the smart path
def _api(gw, method, path, body=None, token=True):
    req = urllib.request.Request(gw.BASE + path, data=json.dumps(body).encode() if body is not None else None,
                                 method=method, headers={"Content-Type": "application/json"})
    if token:
        req.add_header("X-Gateway-Token", gw.lan_token())
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


@pytest.fixture
def leased(live):
    gw = live
    w = World()
    gw.BASE = gw.URL.rsplit("/api/chat", 1)[0]
    gw.ARB = w.arb()
    gw.ARB._loaded = lambda: []
    gw.ARB._store_fn = lambda *a: gw._lease_store(*a)    # the gateway's own wiring into telemetry.db
    gw.WORLD = w
    gw.GPU_LEASE_OLLAMA_WAIT_S = 1
    return gw


def test_lease_writes_need_the_gateway_token(leased):
    gw = leased
    code, body = _api(gw, "POST", "/api/gpu/lease", {"client": "voicelab", "gpu": 0, "mb": 1000}, token=False)
    assert code == 401 and "X-Gateway-Token" in body["error"]
    code, body = _api(gw, "POST", "/api/gpu/lease", {"client": "voicelab", "gpu": 0, "mb": 10})
    assert code == 400


def test_the_lease_lifecycle_over_http(leased):
    gw = leased
    code, l = _api(gw, "POST", "/api/gpu/lease", {"client": "voicelab", "gpu": 0, "mb": 6500, "ttl_s": 30,
                                                  "purpose": "voxcpm2", "wait_s": 0})
    assert code == 200 and l["state"] == "loading" and l["renew_every_s"] == 10
    code, st = _api(gw, "GET", "/api/gpu/status", token=False)       # read-only: loopback is enough
    assert code == 200 and st["leases"][0]["client"] == "voicelab" and st["gate"]["kind"] == "lease"
    code, r = _api(gw, "POST", f"/api/gpu/lease/{l['id']}/renew", {"used_mb": 6000, "loaded": True})
    assert code == 200 and r["state"] == "held" and r["revoke_requested"] is False
    code, r = _api(gw, "DELETE", f"/api/gpu/lease/{l['id']}")
    assert code == 200 and r["released"] is True
    code, r = _api(gw, "POST", f"/api/gpu/lease/{l['id']}/renew", {})
    assert code == 404 and "acquire again" in r["error"]
    rows = gw.tel().leases()
    assert rows and rows[0]["client"] == "voicelab" and rows[0]["end_reason"] == "released"
    assert rows[0]["used_mb"] == 6000 and rows[0]["loaded_at"] and rows[0]["purpose"] == "voxcpm2"


def test_a_lease_that_cannot_fit_answers_503(leased):
    gw = leased
    gw.WORLD.base[0] = 20000
    code, body = _api(gw, "POST", "/api/gpu/lease", {"client": "voicelab", "gpu": 0, "mb": 6500, "wait_s": 0})
    assert code == 503 and body["reason"] == "no_room" and body["detail"]["budget_mb"] == CAP - 20000


def test_an_ollama_load_that_does_not_fit_beside_a_lease_is_refused_with_503(leased):
    gw = leased
    code, l = _api(gw, "POST", "/api/gpu/lease", {"client": "voicelab", "gpu": 0, "mb": 6500, "wait_s": 0})
    _api(gw, "POST", f"/api/gpu/lease/{l['id']}/renew", {"used_mb": 6500, "loaded": True})
    gw.WORLD.base[0] = 6500
    with pytest.raises(urllib.error.HTTPError) as e:
        chat(gw, "big", 100)
    assert e.value.code == 503 and b"gpu_leased" in e.value.read()
    assert _Ollama.calls == []                            # Ollama was never asked to load it
    r = gw.tel().requests()[0]
    assert r["status"] == "refused" and "gpu_leased" in (r.get("flags") or [])
    body = chat(gw, "small", 100).read()                  # one that fits is served as before
    assert b'"done": true' in body and _Ollama.calls == ["small"]


def test_without_leases_the_smart_path_is_unchanged(leased):
    gw = leased
    body = chat(gw, "big", 100).read()
    assert b'"done": true' in body and gw.ARB.status()["gate"] is None   # the ticket was released


def test_leases_open_at_a_restart_are_closed_in_telemetry(tmp_path):
    import telemetry
    st = telemetry.Store(str(tmp_path / "t.db"))
    st.upsert_lease({"id": "a1", "client": "voicelab", "gpu": 0, "mb": 6500, "state": "held",
                     "requested_at": time.time() - 60, "granted_at": time.time() - 59, "evicted": ["gemma3:27b"]})
    st.upsert_lease({"id": "b2", "client": "voicelab", "gpu": 0, "mb": 100, "state": "ended",
                     "requested_at": time.time() - 30, "ended_at": time.time() - 1, "end_reason": "released"})
    assert st.close_open_leases() == 1
    rows = {r["id"]: r for r in st.leases()}
    assert rows["a1"]["end_reason"] == "gateway restart" and rows["a1"]["evicted"] == ["gemma3:27b"]
    assert rows["b2"]["end_reason"] == "released"
    st.close()
