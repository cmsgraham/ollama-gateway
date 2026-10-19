"""Operator panels (2026-10-19): backup freshness, model swaps and load time, local-builder
success per week. Git destinations are real repositories in tmp_path (a bare repo stands in
for the NAS), so the freshness rule is tested against git itself.

    python3 -m pytest tests/test_ops.py -q
"""
import os
import subprocess
import sys
import threading
import time
from datetime import date, datetime

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import ops        # noqa: E402
import telemetry  # noqa: E402


def git(*args, cwd=None, env_ts=None):
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@t")
    if env_ts:
        env["GIT_COMMITTER_DATE"] = env["GIT_AUTHOR_DATE"] = f"@{int(env_ts)} +0000"
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True).stdout


# ------------------------------------------------------------------ unit parsing
UNIT = """[Service]
ExecStartPre=-/bin/sh -c 'mountpoint -q /mnt/nas-home || sudo -n mount /mnt/nas-home'
ExecStart=-/usr/bin/git -C /r/fx push nas --all
ExecStart=-/usr/bin/git -C /r/fx push nas refs/agent-ci/*:refs/agent-ci/*
ExecStart=-/usr/bin/git -C /r/ci push nas --all
ExecStart=-/bin/sh -c 'cd /r/hc && ./sync.sh && git add -A'
ExecStart=/usr/bin/git -C /r/fx push origin main
ExecStart=/usr/bin/git -C /r/ci push origin master
"""


def test_backup_unit_lists_branch_pushes_only():
    assert ops.destinations(UNIT) == {("/r/fx", "nas"): {"--all"}, ("/r/ci", "nas"): {"--all"},
                                      ("/r/fx", "origin"): {"main"}, ("/r/ci", "origin"): {"master"}}


# ------------------------------------------------------------- git freshness
@pytest.fixture
def repo(tmp_path):
    bare = tmp_path / "nas" / "x.git"
    git("init", "-q", "--bare", str(bare))
    work = tmp_path / "x"
    git("init", "-q", "-b", "main", str(work))
    git("remote", "add", "nas", str(bare), cwd=work)
    git("remote", "add", "origin", "https://github.com/someone/x.git", cwd=work)
    old = time.time() - 5 * 3600
    (work / "a").write_text("1")
    git("add", "a", cwd=work)
    git("commit", "-qm", "one", cwd=work, env_ts=old)
    return work, bare, old


def test_in_sync_nas_is_ok_and_verified(repo):
    work, bare, _ = repo
    git("push", "-q", "nas", "--all", cwd=work)
    row = ops.probe_destination(str(work), "nas", ["--all"])
    assert row["kind"] == "nas" and row["verified"] is True
    assert row["state"] == "ok" and row["unbacked"] == 0 and row["lag_s"] == 0
    assert row["last_push"] is not None


def test_old_unpushed_commit_is_stale_new_one_pending(repo):
    work, bare, old = repo
    git("push", "-q", "nas", "--all", cwd=work)
    (work / "b").write_text("2")
    git("add", "b", cwd=work)
    git("commit", "-qm", "two", cwd=work, env_ts=old + 60)
    row = ops.probe_destination(str(work), "nas", ["--all"])
    assert row["state"] == "stale" and row["unbacked"] == 1
    assert row["lag_s"] > ops.GIT_STALE_S
    (work / "c").write_text("3")
    git("add", "c", cwd=work)
    git("commit", "-qm", "three", cwd=work)
    git("push", "-q", "nas", "--all", cwd=work)
    (work / "d").write_text("4")
    git("add", "d", cwd=work)
    git("commit", "-qm", "four", cwd=work)          # now: waiting for the next hourly run
    assert ops.probe_destination(str(work), "nas", ["--all"])["state"] == "pending"


def test_unreadable_nas_falls_back_to_tracking_refs(repo):
    work, bare, _ = repo
    git("push", "-q", "nas", "--all", cwd=work)
    os.rename(bare, str(bare) + ".gone")             # the NAS went away
    row = ops.probe_destination(str(work), "nas", ["--all"])
    assert row["verified"] is False and row["state"] == "unreachable"


def test_github_never_pushed_is_missing_not_stale(repo):
    work, _, _ = repo
    row = ops.probe_destination(str(work), "origin", ["main"])
    assert row["kind"] == "github" and row["verified"] is None
    assert row["state"] == "missing"


# ------------------------------------------------------------- weekly full copy
LOG = """2026-10-12T03:30:01-06:00 start
2026-10-12T05:01:10-06:00 done (812G)
2026-10-19T03:30:01-06:00 start
2026-10-19T04:00:00-06:00 rsync /etc exit 23
2026-10-19T05:00:00-06:00 FAILED: rsync exit 23 - see /var/log/msi31-backup.log
"""


def ts(s):
    return datetime.fromisoformat(s).timestamp()


def test_full_backup_log_parsing_and_states():
    last = ops.parse_full_log(LOG)
    assert last["done"] == ts("2026-10-12T05:01:10-06:00") and last["done_note"] == "812G"
    assert last["failed"] == ts("2026-10-19T05:00:00-06:00")
    now = ts("2026-10-19T06:00:00-06:00")
    idle = {"ActiveState": "inactive", "Result": "exit-code"}
    assert ops.full_backup_status(now=now, log_text=LOG, unit=idle, timer={})["state"] == "failed"
    ok_log = "\n".join(LOG.splitlines()[:2]) + "\n"
    assert ops.full_backup_status(now=now, log_text=ok_log, unit=idle, timer={})["state"] == "ok"
    later = ts("2026-10-21T06:00:00-06:00")
    assert ops.full_backup_status(now=later, log_text=ok_log, unit=idle, timer={})["state"] == "stale"
    first = "2026-10-19T09:49:08-06:00 start\n"
    running = {"ActiveState": "activating", "Result": "success"}
    assert ops.full_backup_status(now=now, log_text=first, unit=running, timer={})["state"] == "running"


# ------------------------------------------------------------------- probes
def test_probe_never_blocks_and_reports_stuck():
    gate = threading.Event()
    p = ops.Probe("t", lambda: gate.wait(5) and {"v": 1}, every=0, stuck_after=0.05)
    t0 = time.time()
    first = p.get()
    assert time.time() - t0 < 0.5 and first["result"] is None
    time.sleep(0.1)
    assert p.get()["stuck"] is True                  # still waiting: reported, not doubled
    gate.set()
    for _ in range(50):
        if p.get()["result"]:
            break
        time.sleep(0.02)
    assert p.get()["result"] == {"v": 1}


# --------------------------------------------------------- swaps and load time
JOURNAL = """time=x level=INFO source=server.go:109 msg="using llama-server for model" model=/m/blobs/sha256-{d}
llama_kv_cache:      CUDA0 KV buffer size =   204.00 MiB
load_tensors:        CUDA0 model buffer size = 1000.00 MiB
time=x level=INFO source=llama_server.go:1362 msg="llama-server started in 72.87 seconds"
time=x level=INFO source=llama_server.go:1362 msg="llama-server started in 72.90 seconds"
"""


@pytest.fixture
def store(tmp_path):
    st = telemetry.Store(str(tmp_path / "t.db"))
    yield st
    st.close()


def test_parser_records_load_seconds_once(store):
    d = "a" * 64
    p = telemetry.JournalParser(store, {d: "m:1"}.get)
    t = time.time() - 50
    kinds = [p.feed(line, ts=t) for line in JOURNAL.format(d=d).splitlines()]
    assert kinds[-2:] == ["started", None]          # the duplicate line is ignored
    loads = store.loads(t - 10)
    assert loads == [{"ts": t, "digest": d, "model": "m:1", "load_s": 72.87}]


def test_backfill_fills_a_known_load_without_duplicating_it(store):
    d = "b" * 64
    t = time.time() - 50
    live = telemetry.JournalParser(store, {d: "m:2"}.get)
    for line in JOURNAL.format(d=d).splitlines()[:3]:          # the old parser never saw "started in"
        live.feed(line, ts=t)
    assert store.loads(t - 10)[0]["load_s"] is None
    back = telemetry.JournalParser(store, lambda _d: None)
    lines = JOURNAL.format(d=d).splitlines()
    assert back.feed(lines[0], ts=t) == "known"
    assert back.feed(lines[3], ts=t + 70) == "started"
    assert [x["load_s"] for x in store.loads(t - 10)] == [72.87]
    store.meta_set("k", 5)
    assert store.meta_get("k") == "5" and store.meta_get("nope", "x") == "x"


def test_swaps_by_day_buckets_loads_and_dxg():
    today = date(2026, 10, 19)
    noon = datetime(2026, 10, 19, 12).timestamp()
    loads = [{"ts": noon, "model": "qwen3.8:27b", "load_s": 20.0},
             {"ts": noon + 60, "model": "qwen3-embedding:0.6b", "load_s": 2.0},
             {"ts": noon - 86400, "model": "gemma3:27b", "load_s": None}]
    pv = [{"t": noon, "dxg": 5, "warn": 1, "state": "degraded"}, {"t": noon + 60, "dxg": 0, "warn": 0, "state": "ok"}]
    rows = ops.swaps_by_day(loads, pv, days=3, today=today)
    assert [r["d"] for r in rows] == ["2026-10-17", "2026-10-18", "2026-10-19"]
    assert rows[2]["loads"] == 2 and rows[2]["embed_loads"] == 1 and rows[2]["load_s"] == 22.0
    assert rows[2]["measured"] == 2 and rows[2]["dxg"] == 5 and rows[2]["degraded_min"] == 1
    assert rows[1]["loads"] == 1 and rows[1]["measured"] == 0
    assert rows[2]["models"][0] == {"model": "qwen3.8:27b", "loads": 1, "load_s": 20.0}


def test_swaps_report_reads_the_store(store):
    d = "c" * 64
    store.add_placement(d, 0, model="m:3", model_mib=1.0, ts=time.time() - 30)
    store.set_load_seconds(d, time.time() - 30, 12.5)
    store.add_pv_sample(time.time() - 20, 3, 0, 1.0, 0.1, "ok")
    rep = ops.swaps_report(store, days=2)
    assert rep["totals"] == {"loads": 1, "load_s": 12.5, "measured": 1, "dxg": 3}


# --------------------------------------------------------- local builder weekly
def H(tid, status, when, **kw):
    return {"task_id": tid, "status": status, "updated_at": when, "started_at": when, **kw}


def test_builder_weekly_matches_scorecard_definitions():
    now = datetime(2026, 10, 19, 12).timestamp()
    history = [
        H("T1", "PASSED", "2026-10-13T10:00:00+00:00"),                         # local, last week
        H("T2", "HUMAN_REQUIRED", "2026-10-14T10:00:00+00:00"),
        H("T2", "PASSED", "2026-10-14T12:00:00+00:00"),                         # escalated after a stall
        H("T3", "HUMAN_REQUIRED", "2026-10-15T10:00:00+00:00", stall_kind="strong_direct"),
        H("T3", "PASSED", "2026-10-15T12:00:00+00:00"),                         # strong_direct by design
        H("T4", "PASSED", "2026-10-19T10:00:00+00:00"),                         # local, this week
        H("T5", "PASSED", "2026-10-19T11:00:00+00:00"),                         # ledger says escalated
        H("T6", "HUMAN_REQUIRED", "2026-10-19T11:00:00+00:00"),                 # never landed: not counted
    ]
    ledger = [{"task_id": "T5", "cell": {"mode": "fix"}, "termination": "ok", "route": {"rule": "repair"}},
              {"task_id": "T6", "cell": {"mode": "fix"}, "termination": "not_run"}]
    res = ops.builder_weekly(history, ledger, weeks=4, now=now)
    weeks = {w["week"]: w for w in res["weeks"]}
    assert weeks["2026-10-12"] == {"week": "2026-10-12", "local": 1, "escalated": 1, "strong_direct": 1, "rate": 50.0}
    assert weeks["2026-10-19"] == {"week": "2026-10-19", "local": 1, "escalated": 1, "strong_direct": 0, "rate": 50.0}
    assert res["current"] == {"local": 2, "escalated": 2, "strong_direct": 1, "rate": 50.0}
    assert res["previous"]["rate"] is None and res["tasks"] == 5


def test_builder_report_reads_project_files(tmp_path):
    (tmp_path / "state").mkdir()
    (tmp_path / "logs").mkdir()
    (tmp_path / "state" / "history.json").write_text(
        '[{"task_id": "T1", "status": "PASSED", "updated_at": "%s"}]' % datetime.now().astimezone().isoformat())
    res = ops.builder_report(str(tmp_path), weeks=4)
    assert res["current"]["local"] == 1 and res["root"] == str(tmp_path)
    assert "error" in ops.builder_report(str(tmp_path / "nope"))
