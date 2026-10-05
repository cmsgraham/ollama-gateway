"""Several Ollama backends: routing per model, one lock per backend, placement remembered.

Runs against a copy of gateway.py:  python3 -m pytest tests/test_backends.py -q
"""
import importlib.util
import json
import os
import shutil
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
GATEWAY = os.path.join(os.path.dirname(HERE), "gateway.py")
A, B = "http://a.test:1", "http://b.test:2"


def load(tmp, upstreams):
    shutil.copy(GATEWAY, tmp / "gateway.py")
    spec = importlib.util.spec_from_file_location(f"gw_backends_{abs(hash(str(tmp)))}", tmp / "gateway.py")
    mod = importlib.util.module_from_spec(spec)
    saved_argv, saved_env = sys.argv, dict(os.environ)
    sys.argv = ["gateway.py"]
    if upstreams is None:
        os.environ.pop("GATEWAY_UPSTREAMS", None)
    else:
        os.environ["GATEWAY_UPSTREAMS"] = upstreams
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv = saved_argv
        os.environ.clear(); os.environ.update(saved_env)
    mod.log = lambda *a: None
    mod.emit_event = lambda *a, **k: None
    return mod


@pytest.fixture
def gw(tmp_path):
    mod = load(tmp_path, f"{A},{B}")
    mod.PS = {A: [], B: []}
    mod.backend_json = lambda base, path, timeout=5: ({"models": mod.PS[base]} if mod.PS.get(base) is not None else {"error": "down"})
    mod._cache.clear()
    return mod


def row(name, vram):
    return {"name": name, "model": name, "size_vram": vram}


def test_single_backend_keeps_the_old_behaviour(tmp_path):
    mod = load(tmp_path, None)
    assert mod.BACKENDS == [mod.UPSTREAM] and mod.backend_for("anything") == mod.UPSTREAM
    assert mod.gen_lock_for(mod.UPSTREAM) is mod._gen_lock


def test_a_loaded_model_is_served_where_it_lives(gw):
    gw.PS[B] = [row("qwen3:8b", 5_000)]
    assert gw.backend_for("qwen3:8b") == B


def test_a_new_model_goes_to_the_least_loaded_backend_and_stays_there(gw):
    gw.PS[A] = [row("qwen3.8:27b", 18_000)]
    assert gw.backend_for("gemma3:27b") == B            # first sight: B is empty
    gw._cache.clear(); gw.PS[A] = []; gw.PS[B] = [row("x", 20_000)]
    assert gw.backend_for("gemma3:27b") == B            # remembered, even though A is emptier now
    saved = json.load(open(gw.BACKENDS_FILE))
    assert saved["assigned"]["gemma3:27b"] == B and saved["backends"] == [A, B]


def test_a_pin_wins_over_everything(gw):
    gw._placement["pins"]["qwen3:8b"] = A
    gw.PS[B] = [row("qwen3:8b", 5_000)]
    assert gw.backend_for("qwen3:8b") == A


def test_ties_break_by_model_count_then_order(gw):
    gw.PS[A] = [row("m1", 1_000), row("m2", 1_000)]
    gw.PS[B] = [row("m3", 2_000)]
    assert gw.backend_for("new") == B                    # same VRAM, fewer models
    gw._cache.clear(); gw.PS[A] = []; gw.PS[B] = []
    assert gw.backend_for("newer") == A                  # all equal: the primary


def test_a_dead_backend_is_not_chosen_and_a_remembered_dead_one_is_replaced(gw):
    gw.PS[B] = None
    assert gw.backend_for("fresh") == A
    gw._placement["assigned"]["old"] = B
    assert gw.backend_for("old") == A


def test_placement_survives_a_restart(gw, tmp_path):
    gw.PS[A] = [row("big", 20_000)]
    assert gw.backend_for("m") == B
    again = load(tmp_path, f"{A},{B}")
    assert again._placement["assigned"]["m"] == B


def test_one_lock_per_backend(gw):
    assert gw.gen_lock_for(A) is not gw.gen_lock_for(B)
    with gw.gen_lock_for(A):
        assert gw.gen_lock_for(B).acquire(blocking=False)
        gw.gen_lock_for(B).release()
        assert not gw.gen_lock_for(A).acquire(blocking=False)


def test_loaded_and_health_cover_every_backend(gw):
    gw.PS[A] = [row("qwen3.8:27b", 18_000)]; gw.PS[B] = [row("qwen3:8b", 5_000)]
    names = {(m["name"], m["backend"]) for m in gw.get_loaded()}
    assert names == {("qwen3.8:27b", A), ("qwen3:8b", B)}
    assert gw.backend_ok() is True
    gw._cache.clear(); gw.PS[B] = None
    assert gw.backend_ok() is False
    st = {s["url"]: s for s in gw.backends_status()}
    assert st[A]["up"] and not st[B]["up"] and st[A]["primary"] and st[A]["loaded"] == ["qwen3.8:27b"]


def test_gen_slot_moves_between_backend_locks(gw):
    with gw._GenSlot(A) as slot:
        assert not gw.gen_lock_for(A).acquire(blocking=False)         # A held
        slot.use(B)
        assert gw.gen_lock_for(A).acquire(blocking=False); gw.gen_lock_for(A).release()   # A released
        assert not gw.gen_lock_for(B).acquire(blocking=False)         # B held
        slot.use(B)                                                   # same backend: no-op
        assert not gw.gen_lock_for(B).acquire(blocking=False)
    assert gw.gen_lock_for(B).acquire(blocking=False); gw.gen_lock_for(B).release()      # released on exit


def test_pinned_unit_journal_maps_cuda0_to_its_physical_gpu(gw, tmp_path, monkeypatch):
    d1 = "f" * 64
    stub = tmp_path / "journalctl"
    stub.write_text("#!/bin/sh\n"
                    "case \"$*\" in *-f*) exit 0;; esac\n"
                    "case \"$*\" in *ollama-b.service*) ;; *) exit 0;; esac\n"
                    f"echo '1700000000.000000 time=x msg=\"using llama-server for model\" model=/b/sha256-{d1}'\n"
                    "echo '1700000001.000000 load_tensors:        CUDA0 model buffer size =  1234.50 MiB'\n")
    stub.chmod(0o755)
    gw.JOURNAL_CMD = str(stub)
    gw.OLLAMA_UNIT_GPUS = {"ollama.service": 0, "ollama-b.service": 1}
    monkeypatch.setattr(gw, "model_name_for_digest", lambda d: "stub:latest")
    gw.journal_follower("ollama-b.service")
    pl = gw.tel().placements()
    assert list(pl[d1]["gpus"].keys()) == [1]                          # the second card, not CUDA0


def test_units_and_offsets_parse_from_the_environment(tmp_path):
    saved = dict(os.environ)
    os.environ["OLLAMA_UNITS"] = "ollama.service, ollama-b.service"
    os.environ["OLLAMA_UNIT_GPUS"] = "ollama.service=0,ollama-b.service=1,junk"
    try:
        mod = load(tmp_path, f"{A},{B}")
    finally:
        os.environ.clear(); os.environ.update(saved)
    assert mod.OLLAMA_UNITS == ["ollama.service", "ollama-b.service"]
    assert mod.OLLAMA_UNIT_GPUS == {"ollama.service": 0, "ollama-b.service": 1}
