"""Persisted telemetry (GW-TEL-001..003): the store, the stats it derives, the
GPU parser, the journal parser, and the smart path end to end against a mock
Ollama so request records carry measured queue / TTFT / generation timings.

    python3 -m pytest tests/test_telemetry.py -q
"""
import importlib.util
import json
import os
import shutil
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import telemetry  # noqa: E402


# --------------------------------------------------------------------- store
@pytest.fixture
def store(tmp_path):
    st = telemetry.Store(str(tmp_path / "t.db"))
    yield st
    st.close()


def test_percentile_interpolates():
    assert telemetry.percentile([], 50) is None
    assert telemetry.percentile([7], 95) == 7
    assert telemetry.percentile([1, 2, 3, 4], 50) == 2.5
    assert telemetry.percentile([10, 20, 30, 40, 50], 95) == 48


def test_request_rows_and_stats(store):
    t0 = time.time() - 600.0
    rows = [
        {"id": 1, "ts": t0 + 1, "model": "a", "requested": "a", "status": "ok", "ms": 100,
         "queue_ms": 0, "ttft_ms": 30, "gen_ms": 60, "in": 10, "out": 5, "route": "explicit",
         "source": "cline", "flags": []},
        {"id": 2, "ts": t0 + 2, "model": "a", "requested": "x-64k", "status": "ok", "ms": 300,
         "queue_ms": 200, "ttft_ms": 50, "gen_ms": 200, "in": 20, "out": 10, "route": "override",
         "source": "cline", "flags": ["empty"]},
        {"id": 3, "ts": t0 + 3, "model": "b", "requested": "a", "status": "FAILED", "ms": 900,
         "fallback": True, "route": "fallback", "source": "python client", "cap_kind": ""},
        {"id": 4, "ts": t0 + 4, "model": "a", "status": "ok", "ms": 500, "cap_kind": "output",
         "in": 1, "out": 1, "route": "alias", "source": "cline", "gen_ms": 400},
    ]
    for r in rows:
        store.add_request(r)
    store.add_request({"t": "x", "path": "/api/tags", "status": "ok", "ms": 1, "ts": t0 + 5},
                      kind="passthrough")
    assert [r["id"] for r in store.recent(2)] == [4, 3]
    assert store.counts()["requests"] == 5

    s = store.stats(t0, t0 + 60, step=30)
    assert s["requests"] == {"total": 4, "ok": 3, "failed": 1, "aborted": 0, "cancelled": 0, "drop": 0, "refused": 0,
                             "fallback": 1, "capped": 1, "empty": 1, "prefill_timeout": 0, "client_gone": 0, "truncated": 0,
                             "passthrough": 1}
    assert s["latency_ms"]["p50"] == 300 and s["latency_ms"]["max"] == 500
    assert s["ttft_ms"]["n"] == 2 and s["ttft_ms"]["p50"] == 40
    assert s["queue_ms"]["max"] == 200
    assert s["tokens"] == {"in": 31, "out": 16, "out_per_s": round(16 / 0.66, 1), "in_per_s": None, "streamed": 0}
    assert [r["id"] for r in store.requests(min_ms=400)] == [4, 3]
    assert s["routing"] == {"explicit": 1, "override": 1, "fallback": 1, "alias": 1}
    assert len(s["series"]) == 3 and s["series"][0]["req"] == 4 and s["series"][0]["passthrough"] == 1
    assert s["series"][0]["p95_ms"] == 480
    m = {x["model"]: x for x in s["by_model"]}
    assert m["a"]["req"] == 3 and m["a"]["share"] == 75.0 and m["a"]["p95_ms"] == 480
    assert m["b"]["failed"] == 1 and m["b"]["p50_ms"] is None
    assert s["by_source"][0]["source"] == "cline"

    # filters and search
    assert [r["id"] for r in store.requests(model="a")] == [4, 2, 1]
    assert [r["id"] for r in store.requests(status="FAILED")] == [3]
    assert [r["id"] for r in store.requests(q="x-64k")] == [2]
    assert [r["id"] for r in store.requests(q="3")] == [3]
    assert store.request(1)["model"] == "a"
    assert store.request(999) is None


def test_correlation_columns_are_queryable(store):
    now = time.time()
    store.add_request({"id": 1, "ts": now - 2, "model": "a", "status": "ok", "ms": 1,
                       "run_id": "run-1", "task_id": "TASK-2.3", "stage": "builder",
                       "project": "snoopy"})
    store.add_request({"id": 2, "ts": now - 1, "model": "a", "status": "ok", "ms": 1})
    assert [r["id"] for r in store.requests(run_id="run-1")] == [1]
    assert [r["id"] for r in store.requests(task_id="TASK-2.3")] == [1]
    assert store.requests(q="TASK-2")[0]["stage"] == "builder"


def test_gpu_samples_series_and_summary(store):
    t0 = int(time.time()) // 60 * 60 - 600
    for i in range(24):                       # 2 minutes of 5 s samples, 2 GPUs
        store.add_gpu_sample(t0 + i * 5, [
            {"index": 0, "used": 18000, "total": 24576, "util": 40 if i < 12 else 0, "temp": 60 + i % 3,
             "power": 200.0, "plimit": 250.0, "sm": 1500, "mem": 9501, "fan": 40,
             "throttle": 4, "pcie_gen": 4, "pcie_w": 16, "rx": 100, "tx": 10},
            {"index": 1, "used": 100, "total": 24576, "util": 0, "temp": 40, "power": 20.0,
             "plimit": 250.0, "sm": 200, "mem": 400, "fan": 0, "throttle": 1, "pcie_gen": 4,
             "pcie_w": 2, "rx": 0, "tx": 0}])
    ser = store.gpu_series(t0, t0 + 120, step=60)
    assert [x["gpu"] for x in ser] == [0, 1]
    g0 = ser[0]["points"]
    assert len(g0) == 2 and g0[0]["util"] == 40 and g0[1]["util"] == 0
    assert g0[0]["temp"] == 62 and g0[0]["n"] == 12 and g0[0]["throttle"] == 4
    summ = {x["gpu"]: x for x in store.gpu_summary(t0, t0 + 120)}
    assert summ[0]["active_ratio"] == 0.5 and summ[0]["idle_alloc_ratio"] == 0.5
    assert summ[1]["active_ratio"] == 0.0 and summ[1]["idle_alloc_ratio"] == 0.0
    assert summ[0]["samples"] == 24 and summ[0]["energy_wh"] == round(200.0 * 24 * 5 / 3600, 1)
    assert telemetry.throttle_reasons(0x44) == ["power_cap", "hw_thermal"]
    assert telemetry.throttle_reasons(None) is None


def test_events_filters(store):
    t0 = time.time() - 100
    store.add_event("model.loaded", "a loaded", entity_type="model", entity_id="a", ts=t0 + 10)
    store.add_event("route.fallback", "fell back", severity="warning", correlation_id=7, ts=t0 + 11,
                    meta={"wanted": "a"})
    store.add_event("gateway.started", "up", ts=t0 + 12)
    assert [e["type"] for e in store.events()] == ["gateway.started", "route.fallback", "model.loaded"]
    assert [e["type"] for e in store.events(severity="warning")] == ["route.fallback"]
    assert store.events(type="model.*")[0]["entity_id"] == "a"
    assert store.events(correlation_id=7)[0]["meta"] == {"wanted": "a"}
    assert [e["type"] for e in store.events(since=t0 + 11)] == ["gateway.started", "route.fallback"]


# ------------------------------------------------------------ journal parser
JOURNAL = """\
time=... msg="using llama-server for model" model=/x/blobs/sha256-{d1}
load_tensors: offloaded 65/65 layers to GPU
load_tensors:        CUDA0 model buffer size = 10240.00 MiB
load_tensors:        CUDA1 model buffer size =  8000.50 MiB
llama_kv_cache:      CUDA0 KV buffer size =  1024.00 MiB
llama_kv_cache:      CUDA1 KV buffer size =   512.00 MiB
sched_reserve:      CUDA0 compute buffer size =   224.10 MiB
time=... msg="using llama-server for model" model=/x/blobs/sha256-{d2}
load_tensors:        CUDA0 model buffer size =   603.87 MiB
llama_kv_cache:      CUDA0 KV buffer size =  1904.00 MiB
"""


def test_journal_parser_places_models(store, tmp_path):
    d1, d2 = "a" * 64, "b" * 64
    names = {d1: "qwen3.8:27b", d2: "qwen3:8b"}
    events = []
    p = telemetry.JournalParser(store, names.get, on_event=lambda m, g, mib, ts: events.append((m, g, mib)))
    now = time.time()
    for line in JOURNAL.format(d1=d1, d2=d2).splitlines():
        p.feed(line, ts=now - 100)
    pl = store.placements()
    assert pl[d1]["model"] == "qwen3.8:27b"
    assert pl[d1]["gpus"] == {0: {"model_mib": 10240.0, "kv_mib": 1024.0, "compute_mib": 224.1},
                              1: {"model_mib": 8000.5, "kv_mib": 512.0, "compute_mib": 0.0}}
    assert pl[d2]["gpus"] == {0: {"model_mib": 603.87, "kv_mib": 1904.0, "compute_mib": 0.0}}
    assert events == [("qwen3.8:27b", 0, 10240.0), ("qwen3.8:27b", 1, 8000.5), ("qwen3:8b", 0, 603.87)]
    # a later load of the same digest replaces the earlier placement
    p.feed(JOURNAL.format(d1=d1, d2=d2).splitlines()[7], ts=now)
    p.feed("load_tensors:        CUDA1 model buffer size =   603.87 MiB", ts=now)
    assert store.placements()[d2]["gpus"] == {1: {"model_mib": 603.87, "kv_mib": 0.0, "compute_mib": 0.0}}
    # buffer lines before any load line are ignored
    q = telemetry.JournalParser(store, names.get)
    assert q.feed("load_tensors:        CUDA0 model buffer size = 1.00 MiB") is None


def test_manifest_digests(tmp_path):
    man = tmp_path / "manifests" / "registry.ollama.ai" / "library" / "qwen3" / "8b"
    man.parent.mkdir(parents=True)
    man.write_text(json.dumps({"layers": [
        {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:" + "c" * 64},
        {"mediaType": "application/vnd.ollama.image.template", "digest": "sha256:" + "d" * 64}]}))
    twin = tmp_path / "manifests" / "registry.ollama.ai" / "library" / "qwen3" / "8b-32k"
    twin.write_text(man.read_text())                       # same blob, another tag
    assert telemetry.manifest_digests(str(tmp_path)) == {"c" * 64: ["qwen3:8b", "qwen3:8b-32k"]}
    assert telemetry.manifest_digests(str(tmp_path / "missing")) == {}


# ------------------------------------------------------------- the gateway
@pytest.fixture
def gw(tmp_path):
    shutil.copy(os.path.join(ROOT, "gateway.py"), tmp_path / "gateway.py")
    shutil.copy(os.path.join(ROOT, "telemetry.py"), tmp_path / "telemetry.py")
    shutil.copy(os.path.join(ROOT, "health.py"), tmp_path / "health.py")
    (tmp_path / "usage.json").write_text(json.dumps({"requests": 0, "input_tokens": 0, "output_tokens": 0,
                                                     "by_model": {}, "since": "2026-09-22", "months": {}}))
    spec = importlib.util.spec_from_file_location("gw_tel_test", tmp_path / "gateway.py")
    mod = importlib.util.module_from_spec(spec)
    saved_argv, sys.argv = sys.argv, ["gateway.py"]
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv = saved_argv
    mod.log = lambda *a: None
    mod.load_usage()
    yield mod
    mod.tel().close()


GPU_CSV = ("0, NVIDIA GeForce RTX 3090, 24576, 18235, 6088, 41, 63, 205.15, 250.00, 1590, 9501, 34, "
           "0x0000000000000044, 4, 16\n"
           "1, NVIDIA GeForce RTX 3090, 24576, 10239, 14084, 59, 68, [N/A], 250.00, 1575, 9501, [N/A], "
           "0x0000000000000004, 4, 2\n")


def test_gpu_parsers(gw):
    g = gw.parse_gpu_csv(GPU_CSV)
    assert g[0]["plimit"] == 250.0 and g[0]["sm"] == 1590 and g[0]["fan"] == 34
    assert g[0]["throttle"] == 0x44 and g[0]["throttle_reasons"] == ["power_cap", "hw_thermal"]
    assert g[0]["pcie_gen"] == 4 and g[0]["pcie_w"] == 16
    assert g[1]["power"] is None and g[1]["fan"] is None          # N/A stays unknown
    assert gw.parse_dmon("# gpu  rxpci  txpci \n# Idx   MB/s   MB/s \n    0    113      8 \n    1    123     23 \n") \
        == {0: (113, 8), 1: (123, 23)}


def test_events_and_api(gw):
    gw.emit_event("model.loaded", "x", entity_type="model", entity_id="x")
    rows = gw.telemetry_api("/_dash/events", "range=1h&type=model.*")["rows"]
    assert rows[0]["message"] == "x"
    assert gw.telemetry_api("/_dash/stats", "range=15m")["requests"]["total"] == 0
    assert gw.telemetry_api("/_dash/telemetry", "")["counts"]["events"] == 1
    assert gw.telemetry_api("/_dash/nope", "") is None


class _MockOllama(BaseHTTPRequestHandler):
    """Streams two NDJSON frames with a pause between them so TTFT and
    generation time are distinguishable."""
    delay = 0.15

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        time.sleep(self.delay)                 # time to first token
        self.wfile.write(json.dumps({"model": body["model"], "message": {"role": "assistant",
                                     "content": "hi"}, "done": False}).encode() + b"\n")
        self.wfile.flush()
        time.sleep(self.delay)                 # generation
        self.wfile.write(json.dumps({"model": body["model"], "message": {"role": "assistant",
                                     "content": ""}, "done": True, "done_reason": "stop",
                                     "prompt_eval_count": 12, "eval_count": 3}).encode() + b"\n")
        self.wfile.flush()


def _serve(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_smart_path_records_measured_timings(gw):
    up = _serve(_MockOllama)
    gw.UPSTREAM = f"http://127.0.0.1:{up.server_port}"
    gw._caps_cache["m"] = (None, frozenset({"completion"}))
    front = _serve(gw.Handler)
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{front.server_port}/api/chat",
            data=json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode(),
            headers={"Content-Type": "application/json", "X-AgentCI-Run": "run-9",
                     "X-AgentCI-Task": "TASK-1", "X-AgentCI-Stage": "builder",
                     "X-AgentCI-Project": "demo"})
        body = urllib.request.urlopen(req, timeout=10).read()
        assert b'"done": true' in body
        rows = gw.tel().requests()
        assert len(rows) == 1
        r = rows[0]
        assert r["model"] == "m" and r["status"] == "ok" and r["route"] == "explicit"
        assert r["in"] == 12 and r["out"] == 3 and r["ms"] >= 300
        assert 100 <= r["ttft_ms"] < 300 and r["gen_ms"] >= 280 and r["decode_ms"] >= 100
        assert r["queue_ms"] < 100 and r["gen_ms"] <= r["ms"]
        assert r["run_id"] == "run-9" and r["task_id"] == "TASK-1" and r["stage"] == "builder"
        assert r["project"] == "demo" and r["ts_end"] > r["ts"]
        st = gw.telemetry_api("/_dash/stats", "range=15m")
        assert st["requests"]["ok"] == 1 and st["ttft_ms"]["n"] == 1
        assert gw.telemetry_api("/_dash/requests", "run=run-9")["rows"][0]["task_id"] == "TASK-1"
    finally:
        front.shutdown()
        up.shutdown()


class _DeadOllama(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        self.send_response(500)
        self.send_header("Content-Type", "application/json")
        body = b'{"error":"boom"}'
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_failed_request_is_recorded_with_events(gw):
    up = _serve(_DeadOllama)
    gw.UPSTREAM = f"http://127.0.0.1:{up.server_port}"
    gw.FALLBACK_CHAIN[:] = []
    gw._caps_cache["m"] = (None, frozenset({"completion"}))
    front = _serve(gw.Handler)
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{front.server_port}/api/chat",
            data=json.dumps({"model": "m", "messages": []}).encode(),
            headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(req, timeout=10)
        assert ei.value.code == 504
        r = gw.tel().requests()[0]
        assert r["status"] == "FAILED" and "boom" in r["error"]
        types = [e["type"] for e in gw.tel().events()]
        assert "request.failed" in types
    finally:
        front.shutdown()
        up.shutdown()


def test_journal_follower_backfills_through_a_stub(gw, tmp_path, monkeypatch):
    """The follower shells out to journalctl; a stub proves the pipeline from
    journal line to placement row to event without a real journal."""
    d1 = "e" * 64
    stub = tmp_path / "journalctl"
    stub.write_text("#!/bin/sh\n"
                    "case \"$*\" in *-f*) exit 0;; esac\n"
                    f"echo '1700000000.000000 time=x msg=\"using llama-server for model\" model=/b/sha256-{d1}'\n"
                    "echo '1700000001.000000 load_tensors:        CUDA1 model buffer size =  1234.50 MiB'\n"
                    "echo '1700000002.000000 llama_kv_cache:      CUDA1 KV buffer size =   100.00 MiB'\n")
    stub.chmod(0o755)
    gw.JOURNAL_CMD = str(stub)
    monkeypatch.setattr(gw, "model_name_for_digest", lambda d: "stub:latest")
    gw.journal_follower()
    pl = gw.tel().placements()
    assert pl[d1]["model"] == "stub:latest" and pl[d1]["gpus"] == {1: {"model_mib": 1234.5, "kv_mib": 100.0, "compute_mib": 0.0}}
    assert [e["type"] for e in gw.tel().events(type="model.placed")] == ["model.placed"]
    # a second run starts at the stored load and stores nothing twice
    gw.journal_follower()
    assert gw.tel().counts()["placements"] == 2 and len(gw.tel().events(type="model.placed")) == 1


def test_cancel_ends_a_live_generation(gw):
    class _Slow(_MockOllama):
        delay = 1.5
    up = _serve(_Slow)
    gw.UPSTREAM = f"http://127.0.0.1:{up.server_port}"
    gw._caps_cache["m"] = (None, frozenset({"completion"}))
    front = _serve(gw.Handler)
    try:
        def go():
            req = urllib.request.Request(
                f"http://127.0.0.1:{front.server_port}/api/chat",
                data=json.dumps({"model": "m", "messages": []}).encode(),
                headers={"Content-Type": "application/json"})
            try:
                urllib.request.urlopen(req, timeout=10).read()
            except Exception:
                pass
        t = threading.Thread(target=go)
        t.start()
        for _ in range(50):
            snap = gw.inflight_snapshot()
            if snap and snap[0].get("gen_start") is not None or (snap and snap[0]["phase_ui"] in ("prefill", "connecting")):
                break
            time.sleep(0.05)
        snap = gw.inflight_snapshot()
        assert snap and snap[0]["phase_ui"] in ("prefill", "connecting") and snap[0]["ctx"] > 0
        rid = snap[0]["id"]
        time.sleep(0.3)
        assert gw.inflight_cancel(rid) is not None
        t.join(10)
        r = gw.tel().requests()[0]
        assert r["status"] == "cancelled"
        assert gw.tel().stats(time.time() - 60)["requests"]["cancelled"] == 1
    finally:
        front.shutdown()
        up.shutdown()


def test_trace_and_runs_aggregate_a_pipeline(store):
    now = time.time()
    base = {"model": "qwen3-coder:30b", "status": "ok", "route": "explicit", "project": "demo"}
    store.add_request({**base, "id": 1, "ts": now - 100, "ts_end": now - 90, "stage": "builder",
                       "run_id": "run-1", "task_id": "TASK-1", "queue_ms": 0, "gen_ms": 8000, "ttft_ms": 500,
                       "ms": 10000, "in": 100, "out": 50})
    store.add_request({**base, "id": 2, "ts": now - 80, "ts_end": now - 70, "stage": "builder",
                       "run_id": "run-1", "task_id": "TASK-1", "queue_ms": 4000, "gen_ms": 5000, "ttft_ms": 700,
                       "ms": 10000, "in": 200, "out": 20, "fallback": True, "route": "fallback",
                       "model": "qwen3:8b"})
    store.add_request({**base, "id": 3, "ts": now - 60, "ts_end": now - 50, "stage": "reviewer",
                       "run_id": "run-1", "task_id": "TASK-1", "queue_ms": 0, "gen_ms": 3000, "ttft_ms": 3000,
                       "ms": 3200, "in": 400, "out": 30, "status": "FAILED", "model": "qwen3.8:27b"})
    store.add_request({**base, "id": 4, "ts": now - 40, "stage": "builder", "run_id": "run-2",
                       "task_id": "TASK-2", "gen_ms": 100, "ms": 100, "in": 1, "out": 1})
    pl = {"d1": {"model": "qwen3-coder:30b", "gpus": {0: {"model_mib": 17000}, 1: {"model_mib": 1}}},
          "d2": {"model": "qwen3:8b", "gpus": {1: {"model_mib": 5000}}}}
    t = store.trace(run_id="run-1", placements=pl)
    assert t["requests"] == 3 and t["failed"] == 1 and t["tokens"] == {"in": 700, "out": 100}
    assert t["window"]["wall_s"] == 50.0 and t["gateway_busy_s"] == 16.0 and t["queue_s"] == 4.0
    assert t["busy_ratio"] == round(16 / 50, 3)
    st = {s["stage"]: s for s in t["stages"]}
    assert st["builder"]["requests"] == 2 and st["builder"]["fallback"] == 1
    assert st["builder"]["queue_p95_ms"] == 3800 and st["builder"]["queue_max_ms"] == 4000
    assert st["builder"]["models"] == {"qwen3-coder:30b": 1, "qwen3:8b": 1}
    assert st["builder"]["routes"] == {"explicit": 1, "fallback": 1}
    assert st["builder"]["gpu_ms"] == {0: 8000, 1: 13000}       # 30b on both cards, 8b on GPU 1
    assert st["reviewer"]["failed"] == 1 and st["reviewer"]["ttft_p50_ms"] == 3000
    assert [r["id"] for r in t["rows"]] == [1, 2, 3] and t["rows"][1]["gpus"] == [1]
    # by task across runs, and the run list
    assert store.trace(task_id="TASK-1", project="demo")["requests"] == 3
    assert store.trace(task_id="TASK-1", project="other")["requests"] == 0
    assert "error" in store.trace()
    runs = store.runs()
    assert [r["run_id"] for r in runs] == ["run-2", "run-1"]
    assert runs[1]["n"] == 3 and runs[1]["failed"] == 1 and runs[1]["tin"] == 700
    assert [r["run_id"] for r in store.runs(project="demo")] == ["run-2", "run-1"]


def test_transition_watchers_emit_events(gw):
    gw.watch_models(["a", "b"])                     # first observation seeds only
    gw.watch_models(["a", "c"])
    types = [(e["type"], e["entity_id"]) for e in gw.tel().events(type="model.*")]
    assert sorted(types) == [("model.loaded", "c"), ("model.unloaded", "b")]
    g = lambda **kw: {"index": 0, "util": 10, "used": 1, "total": 2, "temp": 60, "throttle_reasons": [], **kw}
    gw.watch_gpus([g()])
    gw.watch_gpus([g(throttle_reasons=["power_cap"])])          # not a fault
    gw.watch_gpus([g(throttle_reasons=["hw_thermal"], temp=85)])
    gw.watch_gpus([g(throttle_reasons=["hw_thermal"], temp=90)])
    gw.watch_gpus([g(temp=78)])                                  # warn-5 = 75: not cleared yet
    gw.watch_gpus([g(temp=70)])
    gw.watch_gpus([])
    gw.watch_gpus([g()])
    got = [e["type"] for e in reversed(gw.tel().events(type="gpu.*"))]
    assert got == ["gpu.throttle", "gpu.thermal", "gpu.thermal", "gpu.throttle_cleared",
                   "gpu.thermal_cleared", "gpu.unavailable", "gpu.recovered"]
    sev = [e["severity"] for e in reversed(gw.tel().events(type="gpu.thermal"))]
    assert sev == ["warning", "critical"]


def test_agentci_events_are_ingested_once(gw):
    st = [{"name": "demo", "events": [
        {"timestamp": "2026-09-27T20:00:00+00:00", "run_id": "run-1", "task_id": "TASK-1",
         "attempt": 1, "stage": "BUILDING", "event": "built"},
        {"timestamp": "2026-09-27T20:05:00+00:00", "run_id": "run-1", "task_id": "TASK-1",
         "attempt": 1, "stage": "HUMAN_REQUIRED", "event": "human_required", "reason": "max attempts"}]}]
    gw.ingest_agentci_events(st)
    gw._ac_seen.clear()                              # a restart forgets the memory set...
    gw.ingest_agentci_events(st)                     # ...the store still dedupes
    ev = gw.tel().events(type="agentci.*")
    assert len(ev) == 2
    assert ev[0]["type"] == "agentci.human_required" and ev[0]["severity"] == "error"
    assert ev[0]["source"] == "agent-ci" and ev[0]["correlation_id"] == "run-1"
    assert ev[0]["meta"]["project"] == "demo" and "max attempts" in ev[0]["message"]


class _MockShow(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            self._json({"models": [{"name": "m:latest", "size": 10, "modified_at": "2026-09-01T00:00:00Z"},
                                   {"name": "n:latest", "size": 20, "modified_at": "2026-09-02T00:00:00Z"}]})
        elif self.path == "/api/ps":
            self._json({"models": [{"name": "m:latest", "size": 10, "size_vram": 10, "context_length": 4096,
                                    "expires_at": "2026-09-28T00:00:00Z"}]})
        else:
            self._json({})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        if body.get("model") == "m:latest":
            self._json({"capabilities": ["completion", "tools"], "details": {"family": "qwen3", "parameter_size": "8B",
                        "quantization_level": "Q4", "format": "gguf"}, "model_info": {"qwen3.context_length": 40960}})
        else:
            self._json({"error": "x"})


def test_models_console_is_an_object_per_model(gw):
    up = _serve(_MockShow)
    gw.UPSTREAM = f"http://127.0.0.1:{up.server_port}"
    try:
        gw.tel().add_placement("d" * 64, 1, model="m:latest", model_mib=5000, kv_mib=100)
        gw.tel().add_request({"id": 1, "ts": time.time() - 5, "model": "m:latest", "status": "ok", "ms": 100,
                              "gen_ms": 50, "in": 10, "out": 5, "route": "explicit"})
        d = gw.models_console("1h")
        by = {m["name"]: m for m in d["models"]}
        m = by["m:latest"]
        assert m["state"] == "loaded" and m["gpus"] == {1: {"model_mib": 5000, "kv_mib": 100}}
        assert m["meta"] == {"caps": ["completion", "tools"], "ctx": 40960, "family": "qwen3", "params": "8B",
                             "quant": "Q4", "format": "gguf"}
        assert m["range"]["req"] == 1 and m["range"]["share"] == 100.0 and m["range"]["tok_s"] == 100.0
        n = by["n:latest"]
        assert n["state"] == "unloaded" and n["gpus"] is None and n["meta"]["caps"] is None and n["meta"]["ctx"] is None
        assert d["models"][0]["name"] == "m:latest"          # most requests first
    finally:
        up.shutdown()


def test_stats_groups_by_route_and_stage(store):
    now = time.time()
    store.add_request({"id": 1, "ts": now - 30, "model": "a", "status": "ok", "ms": 100, "route": "explicit",
                       "stage": "builder", "queue_ms": 0, "gen_ms": 80, "in": 1, "out": 1})
    store.add_request({"id": 2, "ts": now - 20, "model": "a", "status": "ok", "ms": 900, "route": "fallback",
                       "fallback": True, "stage": "reviewer", "queue_ms": 6000, "gen_ms": 800, "in": 1, "out": 1,
                       "cap_kind": "output"})
    store.add_request({"id": 3, "ts": now - 10, "model": "b", "status": "FAILED", "ms": 50, "route": "capability",
                       "stage": "builder", "queue_ms": 7000})
    s = store.stats(now - 60, now)
    rt = {g["route"]: g for g in s["by_route"]}
    assert rt["fallback"]["capped"] == 1 and rt["fallback"]["p50_ms"] == 900 and rt["capability"]["ok_rate"] == 0.0
    st = {g["stage"]: g for g in s["by_stage"]}
    assert st["builder"]["req"] == 2 and st["builder"]["queue_s"] == 7.0 and st["reviewer"]["queue_s"] == 6.0
    assert s["queued_share"] == round(2 / 3, 3)
    assert {m["model"]: m.get("queue_s") for m in s["by_model"]} == {"a": 6.0, "b": 7.0}


def test_anomaly_episodes_pair_onsets_with_clears(store):
    now = time.time()
    store.add_event("gpu.thermal", "GPU 0 at 82", severity="warning", entity_type="gpu", entity_id=0, ts=now - 600)
    store.add_event("gpu.thermal", "GPU 0 at 90", severity="critical", entity_type="gpu", entity_id=0, ts=now - 500)
    store.add_event("gpu.thermal_cleared", "back", entity_type="gpu", entity_id=0, ts=now - 400)
    store.add_event("gpu.throttle", "GPU 1 throttling", severity="warning", entity_type="gpu", entity_id=1, ts=now - 300)
    store.add_event("backend.unavailable", "down", severity="critical", entity_type="backend", ts=now - 200)
    store.add_event("backend.recovered", "up", entity_type="backend", ts=now - 100)
    store.add_event("gpu.thermal", "GPU 0 at 81", severity="warning", entity_type="gpu", entity_id=0, ts=now - 50)
    ep = store.anomaly_episodes(now - 3600, now)
    kinds = [(e["kind"], e["open"], e["severity"]) for e in ep["episodes"]]
    assert kinds == [("gpu.thermal", True, "warning"), ("backend.unavailable", False, "critical"),
                     ("gpu.throttle", True, "warning"), ("gpu.thermal", False, "critical")]
    assert ep["episodes"][3]["duration_s"] == 200.0 and ep["episodes"][1]["duration_s"] == 100.0
    freq = {f["kind"] + str(f["entity_id"]): f for f in ep["frequency"]}
    assert freq["gpu.thermal0"]["count"] == 2 and freq["gpu.thermal0"]["open"] is True


def test_impossible_gpu_temperature_is_unknown(gw):
    # a garbage sensor sample (127 C on an idle 3090 at 24 W) must not read as a thermal emergency
    row = "1, NVIDIA GeForce RTX 3090, 24576, 21138, 3438, 0, 127, 24.28, 250.0, 210, 405, 0, 0x1, 4, 2"
    assert gw.parse_gpu_csv(row)[0]["temp"] is None
    ok = row.replace(", 127,", ", 93,")
    assert gw.parse_gpu_csv(ok)[0]["temp"] == 93
