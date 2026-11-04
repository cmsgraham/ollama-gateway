"""The wait for the first token is sized from the prompt, a prefill can be ended, and a
prefill that runs out of time does not walk the fallback chain (2026-09-29).

The incident these tests replay: a ~172k-token agentic prompt, read cold at 650-900
tok/s, was cut by a flat 180 s socket timeout at 50-74% of the prompt; the gateway
fell back to a second cold model, then to one whose 40k window truncated the prompt,
for a client that had already left — and the retry started cold again.

    python3 -m pytest tests/test_prefill.py -q
"""
import importlib.util
import json
import os
import shutil
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import health  # noqa: E402
import telemetry  # noqa: E402


@pytest.fixture
def gw(tmp_path):
    for f in ("gateway.py", "telemetry.py", "health.py"):
        shutil.copy(os.path.join(ROOT, f), tmp_path / f)
    (tmp_path / "usage.json").write_text(json.dumps({"requests": 0, "input_tokens": 0, "output_tokens": 0,
                                                     "by_model": {}, "since": "2026-09-22", "months": {}}))
    spec = importlib.util.spec_from_file_location(f"gw_prefill_{abs(hash(str(tmp_path)))}", tmp_path / "gateway.py")
    mod = importlib.util.module_from_spec(spec)
    saved_argv, saved_env = sys.argv, dict(os.environ)
    sys.argv = ["gateway.py"]
    os.environ.pop("GATEWAY_UPSTREAMS", None)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv = saved_argv
        os.environ.clear(); os.environ.update(saved_env)
    mod.LOGGED = []
    mod.log = lambda *a: mod.LOGGED.append(" ".join(str(x) for x in a))
    mod.load_usage()
    mod._control["override"] = None
    yield mod
    mod.tel().close()


# ------------------------------------------------------------ the allowance
def test_a_small_prompt_keeps_the_old_timeout(gw):
    assert gw.prefill_allowance(1000) == gw.READ_TIMEOUT_STREAM == 180


def test_the_allowance_grows_with_the_prompt(gw):
    assert gw.prefill_allowance(172_000) == 90 + 430            # load + tokens / 400 tok/s
    assert gw.prefill_allowance(172_000) > 270                  # what the incident needed
    # non-streaming replies arrive whole: the old timeout plus what the prompt needs
    assert gw.prefill_allowance(172_000, streaming=False) == 600 + 520


def test_the_estimate_is_calibrated_from_what_ollama_counted(gw):
    assert gw.estimate_ratio("Cline") == gw.ESTIMATE_RATIO_DEFAULT          # nothing seen yet
    gw.learn_estimate("Cline", 35_921, 61_348)                              # 07:51 on the day
    gw.learn_estimate("Cline", 97_901, 172_000)
    assert 1.75 < gw.estimate_ratio("Cline") < 1.76                         # the highest seen
    assert gw.estimate_ratio("python client") == gw.ESTIMATE_RATIO_DEFAULT  # per source
    gw.learn_estimate("Cline", 100, 5000)                                   # tiny prompt: ignored
    assert gw.estimate_ratio("Cline") < 1.76
    gw.learn_estimate("odd", 1000, 9000)
    assert gw.estimate_ratio("odd") == gw.ESTIMATE_RATIO_MAX                # clamped
    gw.learn_estimate("dense", 1000, 600)
    assert gw.estimate_ratio("dense") == 1.0                                # never shrinks the estimate


def test_the_incident_prompt_now_gets_enough_time(gw):
    gw.learn_estimate("Cline", 97_886, 172_000)
    cal = gw.calibrated_tokens(97_901, "Cline")
    assert 171_000 < cal < 173_000
    assert gw.prefill_allowance(cal) >= 500
    # and before any request of that source completed, the default errs on the long side
    assert gw.prefill_allowance(gw.calibrated_tokens(97_901, "never seen")) >= 500


def test_calibration_is_seeded_from_the_records(gw):
    st = gw.tel()
    st.add_request({"id": 1, "ts": time.time() - 60, "source": "Cline", "tokens": 35_921, "in": 61_348,
                    "out": 400, "ctx": 262_144, "status": "ok", "model": "m"})
    st.add_request({"id": 2, "ts": time.time() - 50, "source": "Cline", "tokens": 90_000, "in": 40_933,
                    "out": 10, "ctx": 40_960, "status": "ok", "model": "small"})       # truncated: ignored
    st.add_request({"id": 3, "ts": time.time() - 40, "source": "Cline", "tokens": 90_000, "in": 0,
                    "out": 0, "ctx": 262_144, "status": "drop", "model": "m"})          # never answered
    assert st.estimate_pairs() == [("Cline", 35_921, 61_348)]
    gw.seed_calibration()
    assert 1.70 < gw.estimate_ratio("Cline") < 1.71


# ------------------------------------------------------------ fallbacks must fit
def test_a_fallback_that_cannot_hold_the_prompt_does_not_fit(gw):
    ctx = {"qwen3:8b": 40_960, "qwen3.8:27b": 262_144}
    gw.model_meta = lambda name: {"ctx": ctx.get(name)}
    assert not gw.fits_context("qwen3:8b", 172_000)
    assert gw.fits_context("qwen3.8:27b", 172_000)
    assert gw.fits_context("qwen3:8b", 30_000)
    gw.model_meta = lambda name: (_ for _ in ()).throw(AssertionError("no lookup for a small prompt"))
    assert gw.fits_context("anything", gw.FIT_CHECK_MIN_TOKENS)
    gw.model_meta = lambda name: {"ctx": ctx.get(name)}
    assert gw.fits_context("unknown-model", 900_000)                 # unknown is never refused
    assert not gw.fits_context("qwen3.8:27b", 172_000, window=163_840)   # the pinned window counts


# ------------------------------------------------------------ the watchdog's rules
def row(gw, **kw):
    now = time.monotonic()
    r = {"id": 1, "model": "m", "tokens": 97_901, "tokens_cal": 172_000, "prefill_limit": 520,
         "stall_limit": 75, "start": now, "last": now, "first_byte": None, "resp": object(), "sock": None}
    r.update(kw)
    return r


def test_prefill_is_timed_against_its_own_allowance(gw):
    now = time.monotonic()
    assert gw.watchdog_verdict(row(gw, start=now - 300), now) is None        # 180 s would have killed it
    kind, reason = gw.watchdog_verdict(row(gw, start=now - 521), now)
    assert kind == "prefill" and "allowance 520s" in reason and "172000" in reason


def test_a_queued_request_is_not_timed(gw):
    now = time.monotonic()
    assert gw.watchdog_verdict(row(gw, start=now - 5000, resp=None), now) is None


def test_stall_and_max_count_from_the_first_token(gw):
    now = time.monotonic()
    # 500 s of prefill, then 100 s of steady output: neither limit is reached
    ok = row(gw, start=now - 600, first_byte=now - 100, last=now - 1)
    assert gw.watchdog_verdict(ok, now) is None
    assert gw.watchdog_verdict(row(gw, start=now - 600, first_byte=now - 100, last=now - 80), now)[0] == "stall"
    assert gw.watchdog_verdict(row(gw, start=now - 900, first_byte=now - 421, last=now - 1), now)[0] == "max"
    assert gw.watchdog_verdict(row(gw, aborted="x", start=now - 9999), now) is None      # already ended


def test_a_client_that_hung_up_is_seen(gw):
    a, b = socket.socketpair()
    try:
        assert not gw.client_gone(a)
        b.sendall(b"x")                        # pending bytes are not a hang-up
        assert not gw.client_gone(a)
        a.recv(1)
        b.close()
        assert gw.client_gone(a)
        now = time.monotonic()
        kind, reason = gw.watchdog_verdict(row(gw, sock=a), now)
        assert kind == "client" and "in prefill" in reason
        assert "in the queue" in gw.watchdog_verdict(row(gw, sock=a, resp=None), now)[1]
        gw.ABORT_ON_CLIENT_GONE = False
        assert gw.watchdog_verdict(row(gw, sock=a), now) is None
    finally:
        a.close()
    assert not gw.client_gone(None)
    assert gw.abort_status({"abort_kind": "client"}) == "drop"
    assert gw.abort_status({"abort_kind": "prefill"}) == "aborted"
    assert gw.abort_status({"abort_kind": "operator", "cancelled": True}) == "cancelled"


# ------------------------------------------------------------ a mock Ollama
class _Ollama(BaseHTTPRequestHandler):
    """Like Ollama: NOTHING is sent, headers included, until the first token exists."""
    prefill = {}                  # model -> seconds of silence before the first token
    contexts = {}                 # model -> declared context length
    calls = []                    # models asked to generate, in order
    prompt_eval_count = 12

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        model = body.get("model")
        if self.path == "/api/show":
            out = json.dumps({"capabilities": ["completion"], "details": {},
                              "model_info": {"x.context_length": self.contexts.get(model, 262_144)}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return
        type(self).calls.append(model)
        time.sleep(self.prefill.get(model, 0))
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            self.wfile.write(json.dumps({"model": model, "message": {"role": "assistant", "content": "hi"},
                                         "done": False}).encode() + b"\n")
            self.wfile.write(json.dumps({"model": model, "message": {"role": "assistant", "content": ""},
                                         "done": True, "done_reason": "stop",
                                         "prompt_eval_count": self.prompt_eval_count,
                                         "eval_count": 3}).encode() + b"\n")
            self.wfile.flush()
        except OSError:
            pass                                   # the gateway closed the connection


def _serve(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.fixture
def live(gw):
    """The gateway in front of a mock Ollama, with a fast watchdog."""
    _Ollama.prefill, _Ollama.contexts, _Ollama.calls = {}, {}, []
    up = _serve(_Ollama)
    gw.UPSTREAM = f"http://127.0.0.1:{up.server_port}"
    gw.BACKENDS[:] = [gw.UPSTREAM]
    gw.FALLBACK_CHAIN[:] = ["second", "small"]
    gw.WATCHDOG_TICK = 0.1
    gw.READ_TIMEOUT_STREAM = 1
    gw.PREFILL_LOAD_SECONDS = 0
    gw.PREFILL_FLOOR_TOK_S = 1000
    gw.PREFILL_BACKSTOP_SECONDS = 5
    threading.Thread(target=gw.watchdog, daemon=True).start()
    front = _serve(gw.Handler)
    gw.URL = f"http://127.0.0.1:{front.server_port}/api/chat"
    yield gw
    front.shutdown(); up.shutdown()


def chat(gw, model, chars, timeout=20):
    req = urllib.request.Request(gw.URL, data=json.dumps(
        {"model": model, "messages": [{"role": "user", "content": "x" * chars}]}).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "python-test"})
    return urllib.request.urlopen(req, timeout=timeout)


def test_a_long_prefill_inside_its_allowance_is_served(live):
    gw = live
    # 7000 chars -> 2001 estimated -> x2 default -> 4003 tokens -> 4 s at the test's 1000 tok/s
    _Ollama.prefill = {"big": 2.0}               # twice the flat timeout (1 s) that used to apply
    body = chat(gw, "big", 7000).read()
    assert b'"done": true' in body and _Ollama.calls == ["big"]
    r = gw.tel().requests()[0]
    assert r["status"] == "ok" and r["model"] == "big" and not r["fallback"]
    assert r["ttft_ms"] >= 1900 and not r.get("flags")


def test_a_big_prompt_that_runs_out_of_time_does_not_walk_the_chain(live):
    gw = live
    gw.PREFILL_NO_FALLBACK_TOKENS = 1000
    _Ollama.prefill = {"big": 30}
    t = time.monotonic()
    with pytest.raises(urllib.error.HTTPError) as e:
        chat(gw, "big", 1750)                   # 501 est -> 1003 tokens -> allowance 1 s
    took = time.monotonic() - t
    assert e.value.code == 504 and took < 4      # the watchdog ended the prefill, not the mock's 30 s
    msg = json.loads(e.value.read())["error"]
    assert "no first token" in msg and "retry to resume" in msg
    assert _Ollama.calls == ["big"]              # 'second' and 'small' were never asked
    r = gw.tel().requests()[0]
    assert r["status"] == "aborted" and r["flags"] == ["prefill_timeout"] and r["model"] == "big"
    assert gw.tel().stats(time.time() - 60)["requests"]["prefill_timeout"] == 1
    ev = [x["type"] for x in gw.tel().events(time.time() - 60)]
    assert "request.prefill_timeout" in ev


def test_a_small_prompt_with_no_first_token_is_a_wedge_and_falls_back(live):
    gw = live
    _Ollama.prefill = {"wedged": 30}
    body = chat(gw, "wedged", 100).read()
    assert b'"done": true' in body and _Ollama.calls == ["wedged", "second"]
    r = gw.tel().requests()[0]
    assert r["status"] == "ok" and r["model"] == "second" and r["fallback"]
    assert r["flags"] == ["prefill_timeout"]     # what went wrong on the way stays on the record


# ------------------------------------------- a client may pin its model and its wait
# 2026-11-03, TASK-5.4 #706: a thinking reviewer (gemma4:31b) wrote nothing visible for
# 12 min, the prompt-sized allowance ran out at 749 s while its client waited 1200 s, and
# the chain served the review with qwen3.8:27b - the builder's own family.
def pinned_chat(gw, model, chars, headers, timeout=20):
    req = urllib.request.Request(gw.URL, data=json.dumps(
        {"model": model, "messages": [{"role": "user", "content": "x" * chars}]}).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "python-test", **headers})
    return urllib.request.urlopen(req, timeout=timeout)


def test_client_overrides_read_only_what_is_well_formed(gw):
    assert gw.client_overrides({}) == (False, None)
    assert gw.client_overrides({"X-Gateway-Fallback": "None", "X-Gateway-Wait-Seconds": "1185"}) == (True, 1185)
    assert gw.client_overrides({"X-Gateway-Fallback": "chain", "X-Gateway-Wait-Seconds": "soon"}) == (False, None)
    assert gw.client_overrides({"X-Gateway-Wait-Seconds": "-5"}) == (False, None)
    assert gw.client_overrides({"X-Gateway-Wait-Seconds": "99999"})[1] == gw.CLIENT_WAIT_MAX_SECONDS


def test_a_pinned_request_is_never_served_by_another_model(live):
    gw = live
    _Ollama.prefill = {"judge": 30}              # the small-prompt wedge that used to fall back
    with pytest.raises(urllib.error.HTTPError) as e:
        pinned_chat(gw, "judge", 100, {"X-Gateway-Fallback": "none"})
    assert e.value.code == 504 and _Ollama.calls == ["judge"]
    r = gw.tel().requests()[0]
    assert r["model"] == "judge" and not r["fallback"]


def test_a_declared_wait_outlasts_the_prompt_sized_allowance(live):
    gw = live
    _Ollama.prefill = {"judge": 2.5}             # past the 1 s allowance, inside the client's 4 s
    body = pinned_chat(gw, "judge", 100, {"X-Gateway-Fallback": "none",
                                          "X-Gateway-Wait-Seconds": "4"}).read()
    assert b'"done": true' in body and _Ollama.calls == ["judge"]
    r = gw.tel().requests()[0]
    assert r["status"] == "ok" and r["model"] == "judge" and not r.get("flags")


def test_a_fallback_too_small_for_the_prompt_is_left_out(live):
    gw = live
    _Ollama.contexts = {"small": 4096}
    _Ollama.prefill = {"big": 0}
    assert b'"done": true' in chat(gw, "big", 35_000).read()       # ~20k calibrated tokens
    assert any("[fit] fallback small skipped" in l for l in gw.LOGGED)
    assert not any("fallback second skipped" in l for l in gw.LOGGED)


def test_a_client_that_leaves_during_prefill_frees_the_slot(live):
    gw = live
    _Ollama.prefill = {"slow": 30}
    s = socket.create_connection(("127.0.0.1", int(gw.URL.split(":")[2].split("/")[0])))
    payload = json.dumps({"model": "slow", "messages": [{"role": "user", "content": "x" * 400_000}]}).encode()
    s.sendall(b"POST /api/chat HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
              b"Content-Length: " + str(len(payload)).encode() + b"\r\n\r\n" + payload)
    time.sleep(0.6)
    assert [r["phase_ui"] for r in gw.inflight_snapshot()] == ["prefill"]
    s.close()                                     # the client gives up
    deadline = time.monotonic() + 3
    while gw.inflight_snapshot() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert gw.inflight_snapshot() == []           # ended long before the allowance (~228 s)
    r = gw.tel().requests()[0]
    assert r["status"] == "drop" and r["flags"] == ["client_gone"]
    assert _Ollama.calls == ["slow"]
    # the slot is free: the next request is served at once
    _Ollama.prefill = {}
    assert b'"done": true' in chat(gw, "next", 100).read()


def test_the_cancel_button_ends_a_prefill(live):
    gw = live
    _Ollama.prefill = {"slow": 30}
    out = {}

    def call():
        try:
            chat(gw, "slow", 400_000)
        except urllib.error.HTTPError as e:
            out["code"] = e.code
    th = threading.Thread(target=call)
    th.start()
    time.sleep(0.6)
    rid = gw.inflight_snapshot()[0]["id"]
    assert gw.inflight_cancel(rid) is not None
    th.join(3)
    assert not th.is_alive() and out["code"] == 499
    assert gw.tel().requests()[0]["status"] == "cancelled"


def test_completed_requests_teach_the_estimate(live):
    gw = live
    _Ollama.prompt_eval_count = 1800
    try:
        chat(gw, "m", 3500).read()               # 1001 estimated, 1800 counted
    finally:
        _Ollama.prompt_eval_count = 12
    assert 1.79 < gw.estimate_ratio("python client") < 1.81


def test_upstream_errors_still_carry_ollamas_message(gw):
    class Bad(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            out = b'{"error":"\\"m\\" does not support chat"}'
            self.send_response(400)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
    up = _serve(Bad)
    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            gw.open_upstream("/api/chat", b"{}", 5, base=f"http://127.0.0.1:{up.server_port}")
        assert e.value.code == 400 and b"does not support chat" in e.value.read(300)
    finally:
        up.shutdown()


# ------------------------------------------------------------ health
def stats(**req):
    base = {"total": 20, "ok": 20, "failed": 0, "aborted": 0, "fallback": 0, "capped": 0, "empty": 0}
    base.update(req)
    return {"requests": base}


def test_health_names_the_loop(gw):
    one = health.health(stats(prefill_timeout=1), [], [], [])
    assert one["state"] == "degraded" and one["reasons"][0]["rule"] == "prefill_timeout"
    two = health.health(stats(prefill_timeout=2), [], [], [])
    assert two["state"] == "critical" and "retrying into the same wall" in two["reasons"][0]["message"]
    assert two["reasons"][0]["numbers"] == {"prefill_timeout": 2}
    assert health.health(stats(client_gone=1), [], [], [])["state"] == "healthy"
    gone = health.health(stats(client_gone=2), [], [], [])
    assert gone["state"] == "degraded" and gone["reasons"][0]["rule"] == "client_gone"
    recs = health.recommendations(two["reasons"] + gone["reasons"])
    assert {r["rule"] for r in recs} == {"prefill_timeout", "client_gone"}


def test_a_prompt_cut_by_ollama_is_named(gw):
    # measured on the day: num_ctx 262144, the prompt was 271371 tokens, Ollama read 131074
    assert gw.prompt_truncated(164_709, 131_074, 262_144)
    assert not gw.prompt_truncated(97_901, 172_000, 262_144)       # a long prompt that fits
    assert not gw.prompt_truncated(74_000, 131_074, 262_144)       # half a window by coincidence
    assert not gw.prompt_truncated(0, 131_074, 262_144)
    cut = health.health(stats(truncated=1), [], [], [])
    assert cut["state"] == "degraded" and cut["reasons"][0]["rule"] == "prompt_truncated"
    assert health.recommendations(cut["reasons"])[0]["rule"] == "prompt_truncated"


def test_fit_uses_the_typical_ratio_and_time_the_highest(gw):
    for est, actual in ((1000, 1500), (1000, 1600), (1000, 1900)):
        gw.learn_estimate("Cline", est, actual)
    assert gw.estimate_ratio("Cline") == 1.9 and gw.estimate_ratio("Cline", "typical") == 1.6
    assert gw.estimate_ratio("new", "typical") == gw.CTX_ESTIMATE_SAFETY
    assert gw.calibrated_tokens(100_000, "Cline", "typical") == 160_001


def test_a_truncated_prompt_is_flagged_end_to_end(live):
    gw = live
    gw.CTX_CAP = 4096
    gw.CTX_BUCKETS[:] = [4096]
    _Ollama.prompt_eval_count = 2048 + 2            # what Ollama reports after cutting to half of 4096
    try:
        chat(gw, "m", 35_000).read()                # 10001 estimated tokens into a 4096 window
    finally:
        _Ollama.prompt_eval_count = 12
    r = gw.tel().requests()[0]
    assert "prompt_truncated" in r["flags"] and r["status"] == "ok"
    assert gw.tel().stats(time.time() - 60)["requests"]["truncated"] == 1
    assert gw.estimate_ratio("python client") == gw.ESTIMATE_RATIO_DEFAULT     # it taught nothing


# ------------------------------------------------------------ refuse, do not cut
CTX_BODY = ('{"error":{"code":400,"message":"request (332953 tokens) exceeds the available context size '
            '(262144 tokens), try increasing it","type":"exceed_context_size_error","n_prompt_tokens":332953,'
            '"n_ctx":262144}}')


class _Strict(_Ollama):
    """Refuses a prompt over `limit` characters the way llama-server does under Ollama."""
    limit = {}
    bodies = []

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(n) or b"{}"
        body = json.loads(raw)
        if self.path != "/api/show":
            type(self).bodies.append(body)
            size = sum(len(m.get("content") or "") for m in body.get("messages") or [])
            if body.get("truncate") is False and size > self.limit.get(body.get("model"), 10**9):
                _Ollama.calls.append(body.get("model"))
                out = json.dumps({"error": CTX_BODY}).encode()
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
                return
        self.rfile = __import__("io").BytesIO(raw)
        self.headers.replace_header("Content-Length", str(len(raw)))
        _Ollama.do_POST(self)


@pytest.fixture
def strict(gw):
    _Ollama.prefill, _Ollama.contexts, _Ollama.calls = {}, {}, []
    _Strict.limit, _Strict.bodies = {}, []
    up = _serve(_Strict)
    gw.UPSTREAM = f"http://127.0.0.1:{up.server_port}"
    gw.BACKENDS[:] = [gw.UPSTREAM]
    gw.FALLBACK_CHAIN[:] = ["second", "small"]
    gw.WATCHDOG_TICK = 0.1
    gw.HEADERS_HOLD_SECONDS = 0.4
    gw.HEADERS_HOLD_OVERSIZE_SECONDS = 0.4
    gw.HEARTBEAT_SECONDS = 0.3
    threading.Thread(target=gw.watchdog, daemon=True).start()
    front = _serve(gw.Handler)
    gw.PORT = front.server_port
    gw.URL = f"http://127.0.0.1:{front.server_port}/api/chat"
    yield gw
    front.shutdown(); up.shutdown()


def test_every_request_asks_not_to_be_truncated_and_agentic_ones_to_stay_warm(strict):
    gw = strict
    chat(gw, "m", 100).read()
    plain = _Strict.bodies[-1]
    assert plain["truncate"] is False and "keep_alive" not in plain and "shift" not in plain
    req = urllib.request.Request(gw.URL, data=json.dumps(
        {"model": "m", "truncate": True, "keep_alive": "5m", "tools": [{"type": "function", "function": {"name": "f"}}],
         "messages": [{"role": "user", "content": "hi"}]}).encode(), headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=10).read()
    own = _Strict.bodies[-1]
    assert own["truncate"] is True and own["keep_alive"] == "5m"          # the client's own choice stands
    req = urllib.request.Request(gw.URL, data=json.dumps(
        {"model": "m", "tools": [{"type": "function", "function": {"name": "f"}}],
         "messages": [{"role": "user", "content": "hi"}]}).encode(), headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=10).read()
    assert _Strict.bodies[-1]["keep_alive"] == "2h" and gw.kept_warm_models() == {"m"}


def test_an_oversized_prompt_is_refused_in_the_standard_contract(strict):
    gw = strict
    _Strict.limit = {"m": 1000, "second": 1000, "small": 1000}
    with pytest.raises(urllib.error.HTTPError) as e:
        chat(gw, "m", 5000)
    assert e.value.code == 400
    msg = json.loads(e.value.read())["error"]
    assert msg.startswith("context_length_exceeded: This model's maximum context length is 262144 tokens")
    assert "resulted in 332953 tokens" in msg and "prompt is too long" in msg
    assert _Ollama.calls == ["m"]                       # the chain was not walked with the same prompt
    r = gw.tel().requests()[0]
    assert r["status"] == "refused" and r["flags"] == ["context_exceeded"] and r["in"] == 332953
    assert gw.tel().stats(time.time() - 60)["requests"]["refused"] == 1
    assert "request.context_exceeded" in [x["type"] for x in gw.tel().events(time.time() - 60)]
    # the exact count taught the estimate: 1429 estimated, 332953 counted -> clamped to the maximum
    assert gw.estimate_ratio("python client") == gw.ESTIMATE_RATIO_MAX


def test_the_openai_path_gets_the_openai_error(strict):
    gw = strict
    _Strict.limit = {"m": 1000}
    req = urllib.request.Request(f"http://127.0.0.1:{gw.PORT}/v1/chat/completions", data=json.dumps(
        {"model": "m", "stream": True, "messages": [{"role": "user", "content": "x" * 5000}]}).encode(),
        headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=10)
    err = json.loads(e.value.read())["error"]
    assert e.value.code == 400 and err["code"] == "context_length_exceeded"
    assert err["type"] == "invalid_request_error" and err["param"] == "messages"


def test_only_a_model_with_a_larger_window_is_tried(strict):
    gw = strict
    _Strict.limit = {"m": 1000}
    _Ollama.contexts = {"m": 262_144, "second": 1_000_000, "small": 4096}
    body = chat(gw, "m", 5000).read()
    assert b'"done": true' in body and _Ollama.calls == ["m", "second"]
    assert gw.tel().requests()[0]["model"] == "second"


def test_context_error_is_recognised_only_as_such(gw):
    assert gw.context_error(CTX_BODY) == (332953, 262144)
    assert gw.context_error(json.dumps({"error": CTX_BODY})) == (332953, 262144)      # as Ollama relays it
    assert gw.context_error('{"error":{"type":"exceed_context_size_error"}}') == (None, None)
    assert gw.context_error('{"error":"\\"m\\" does not support chat"}') is None
    assert gw.context_error("") is None
    assert gw.duration_seconds("2h") == 7200 and gw.duration_seconds("1h30m") == 5400
    assert gw.duration_seconds(90) == 90 and gw.duration_seconds("soon") is None


# ------------------------------------------------------------ early headers, keep-alive
def raw_stream(port, path, body, seconds):
    """The bytes as they arrive, with the time each chunk came in."""
    s = socket.create_connection(("127.0.0.1", port))
    payload = json.dumps(body).encode()
    s.sendall(f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
              f"Content-Length: {len(payload)}\r\n\r\n".encode() + payload)
    s.settimeout(seconds)
    t0, got = time.monotonic(), []
    try:
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            got.append((round(time.monotonic() - t0, 2), chunk))
    except socket.timeout:
        pass
    s.close()
    return got


def test_a_silent_stream_gets_headers_then_keepalives_then_the_answer(strict):
    gw = strict
    _Ollama.prefill = {"m": 1.6}
    got = raw_stream(gw.PORT, "/api/chat", {"model": "m", "messages": [{"role": "user", "content": "x" * 7000}]}, 8)
    data = b"".join(c for _t, c in got)
    head, _, body = data.partition(b"\r\n\r\n")
    assert head.startswith(b"HTTP/1.0 200") or head.startswith(b"HTTP/1.1 200")
    assert b"application/x-ndjson" in head and b"X-Gateway-Early-Headers: 1" in head
    assert got[0][0] < 1.0                              # headers long before the first token (1.6 s)
    lines = body.split(b"\n")
    assert lines[0] == b"" and lines.count(b"") >= 3    # keep-alives are blank lines
    answer = [json.loads(l) for l in lines if l.strip()]
    assert answer[-1]["done"] is True and answer[0]["message"]["content"] == "hi"
    assert head.count(b"HTTP/1.") == 1 and b"HTTP/1." not in body        # one response, not two
    r = gw.tel().requests()[0]
    assert r["status"] == "ok" and r["early_headers"] is True and r["keepalives"] >= 3


def test_the_sse_stream_gets_comment_keepalives(strict):
    gw = strict
    _Ollama.prefill = {"m": 1.2}
    got = raw_stream(gw.PORT, "/v1/chat/completions",
                     {"model": "m", "stream": True, "messages": [{"role": "user", "content": "x" * 7000}]}, 8)
    head, _, body = b"".join(c for _t, c in got).partition(b"\r\n\r\n")
    assert b"text/event-stream" in head
    assert body.startswith(b": keep-alive\n\n") and body.count(b": keep-alive\n\n") >= 2
    assert b"data: [DONE]" in body and b'"content": "hi"' in body


def test_a_fast_answer_gets_no_early_headers(strict):
    gw = strict
    got = raw_stream(gw.PORT, "/api/chat", {"model": "m", "messages": [{"role": "user", "content": "hi"}]}, 5)
    head, _, body = b"".join(c for _t, c in got).partition(b"\r\n\r\n")
    assert b"X-Gateway-Early-Headers" not in head and not body.startswith(b"\n")
    assert gw.tel().requests()[0]["early_headers"] is False


def test_an_error_after_the_headers_is_reported_in_band(strict):
    gw = strict
    gw.PREFILL_NO_FALLBACK_TOKENS = 1000
    gw.READ_TIMEOUT_STREAM = 1
    gw.PREFILL_LOAD_SECONDS = 0
    gw.PREFILL_FLOOR_TOK_S = 1000
    _Ollama.prefill = {"big": 30}
    got = raw_stream(gw.PORT, "/api/chat", {"model": "big", "messages": [{"role": "user", "content": "x" * 1750}]}, 8)
    head, _, body = b"".join(c for _t, c in got).partition(b"\r\n\r\n")
    assert b" 200 " in head.split(b"\r\n")[0] + b" "     # the status was already committed
    last = json.loads([l for l in body.split(b"\n") if l.strip()][-1])
    assert "no first token" in last["error"] and got[-1][0] < 4
    assert gw.tel().requests()[0]["flags"] == ["prefill_timeout"]


def test_a_refusal_inside_the_hold_keeps_its_real_status(strict):
    gw = strict
    gw.HEADERS_HOLD_SECONDS = gw.HEADERS_HOLD_OVERSIZE_SECONDS = 5
    _Strict.limit = {"m": 1000}
    got = raw_stream(gw.PORT, "/api/chat", {"model": "m", "messages": [{"role": "user", "content": "x" * 5000}]}, 5)
    head = b"".join(c for _t, c in got).partition(b"\r\n\r\n")[0]
    assert b" 400 " in head.split(b"\r\n")[0] + b" "


def test_a_card_kept_warm_on_purpose_is_not_an_idle_finding(gw):
    g = [{"index": 0, "used": 18000, "total": 24576, "util": 0, "temp": 50, "throttle_reasons": []}]
    summ = [{"gpu": 0, "idle_alloc_ratio": 0.97}]
    assert [r["rule"] for r in health.health(stats(), g, [], summ)["reasons"]] == ["idle_allocation"]
    assert health.health(stats(), g, [], summ, kept_warm_gpus={0})["state"] == "healthy"
    big = health.health(stats(refused=2), [], [], [])
    assert big["state"] == "degraded" and big["reasons"][0]["rule"] == "context_exceeded"
    assert health.recommendations(big["reasons"])[0]["rule"] == "context_exceeded"


# ------------------------------------------------------------ unload is confirmed, not assumed
class _Ps(BaseHTTPRequestHandler):
    loaded = ["m"]
    obeys = True
    asked = []

    def log_message(self, *a):
        pass

    def _json(self, obj):
        out = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def do_GET(self):
        self._json({"models": [{"name": n} for n in self.loaded]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0) or 0)) or b"{}")
        type(self).asked.append(body)
        if body.get("keep_alive") == 0 and self.obeys and body["model"] in self.loaded:
            type(self).loaded = [n for n in self.loaded if n != body["model"]]
        self._json({"done": True, "done_reason": "unload"})


def test_unload_goes_through_the_api_and_is_confirmed(gw):
    _Ps.loaded, _Ps.obeys, _Ps.asked = ["m", "other"], True, []
    up = _serve(_Ps)
    gw.UPSTREAM = f"http://127.0.0.1:{up.server_port}"
    gw.BACKENDS[:] = [gw.UPSTREAM]
    try:
        gw._kept_warm["m"] = time.time() + 600
        assert gw.unload_model("m", confirm=2) is True
        assert _Ps.asked == [{"model": "m", "keep_alive": 0}] and _Ps.loaded == ["other"]
        assert gw.kept_warm_models() == set()
        _Ps.obeys = False
        assert gw.unload_model("other", confirm=1) is False          # still loaded: said so
    finally:
        up.shutdown()


def test_the_history_rag_is_named_even_on_the_serving_alias(gw):
    assert gw.classify_source("history-rag/2 python-requests", "127.0.0.1", "/api/chat", False, "qwen3.8:27b-64k") == "history RAG"
    assert gw.classify_source("ai-sdk/provider-utils/5.0.30 runtime/node.js", "127.0.0.1", "/api/chat", False, "qwen3.8:27b-64k") == "Cline"
    assert gw.classify_source("python-requests/2.34.2", "127.0.0.1", "/api/chat", False, "qwen3.8:27b") == "python client"
