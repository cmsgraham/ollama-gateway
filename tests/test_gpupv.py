"""The GPU-PV link watch: lines are classified, rates are measured, the verdict
fires on the numbers it names, and the sampler never has to kill anything."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gpupv  # noqa: E402
import health  # noqa: E402
import telemetry  # noqa: E402

TIMEOUT = "misc dxg: dxgk: dxgvmb_send_sync_msg: wait_for_completion failed: fffffe00"
ORPHAN = "misc dxg: dxgk: process_completion_packet: did not find packet to complete"
NVML = "misc dxg: dxgk: dxgkio_query_adapter_info: Ioctl failed: -512"
ESCAPE = "misc dxg: dxgk: dxgkio_escape: Ioctl failed: -512"
ALLOC = "misc dxg: dxgk: create_existing_sysmem: get_user_pages_fast failed: 427"
HWQ = "misc dxg: dxgk: dxgvmb_send_create_hwqueue: failed fffffe00"
WARN = ("WARNING: CPU: 19 PID: 1066 at drivers/hv/dxgkrnl/dxgvmbus.c:3095 "
        "dxgvmb_send_wait_sync_object_gpu+0x271/0x290")


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def test_every_known_line_has_a_kind_and_others_are_ignored():
    assert gpupv.classify(TIMEOUT) == "timeout"
    assert gpupv.classify(ORPHAN) == "orphan"
    assert gpupv.classify(NVML) == "nvml"
    assert gpupv.classify(ESCAPE) == "nvml"
    assert gpupv.classify(ALLOC) == "alloc"
    assert gpupv.classify(HWQ) == "alloc"      # a queue the host refused, not a timeout
    assert gpupv.classify(WARN) == "warning"
    assert gpupv.classify("misc dxg: dxgk: dxgkio_escape: Ioctl failed: -19") == "nodev"
    assert gpupv.classify("misc dxg: dxgk: dxgkio_query_adapter_info: Ioctl failed: -19") == "nodev"
    for probe in ("misc dxg: dxgk: dxgkio_escape: Ioctl failed: -22",
                  "misc dxg: dxgk: dxgkio_query_adapter_info: Ioctl failed: -22",
                  "misc dxg: dxgk: dxgkio_query_adapter_info: Ioctl failed: -2",
                  "misc dxg: dxgk: dxgkio_is_feature_enabled: Ioctl failed: -22",
                  "misc dxg: dxgk: dxgkio_reserve_gpu_va: Ioctl failed: -75"):
        assert gpupv.classify(probe) == "probe", probe
    assert gpupv.classify("sd 0:0:0:4: [sde] Synchronizing SCSI cache") is None
    assert gpupv.classify("hv_vmbus: registering driver dxgkrnl") is None


def test_rates_are_per_minute_over_the_window_and_warnings_are_kept_apart():
    clk = Clock()
    w = gpupv.DxgWatch(now=clk)
    for i in range(30):                      # 30 lines spread over the last 15 min
        w.feed(TIMEOUT if i % 2 else ORPHAN, ts=clk.t - 900 + i * 30)
    w.feed(WARN, ts=clk.t - 10)
    w.feed(NVML, ts=clk.t - 7200)            # two hours ago: outside the window, inside the day
    assert w.count(15) == 31
    assert w.rate(15) == 30 / 15             # the warning is not an error line
    assert w.count(15, ("warning",)) == 1
    snap = w.snapshot()
    assert snap["count_24h"] == 32 and snap["since_boot"] == 32
    assert snap["kinds_24h"]["nvml"] == 1 and snap["warnings_15m"] == 1


def test_lines_while_the_driver_probes_at_boot_count_toward_the_boot_total_not_the_rate():
    clk = Clock()
    w = gpupv.DxgWatch(now=clk)
    w.boot_at = clk.t - 240                  # booted 4 min ago, as on 2026-10-05 17:33
    for i in range(33):                      # the probe burst of the first two minutes
        w.feed("misc dxg: dxgk: dxgkio_query_adapter_info: Ioctl failed: -22", ts=w.boot_at + 60 + i)
    w.feed(WARN, ts=w.boot_at + 90)          # a WARNING trace is never settled away
    assert w.rate(15) == 0 and w.count(15, ("warning",)) == 1
    snap = w.snapshot()
    assert snap["since_boot"] == 34 and snap["boot_settle"] == 33
    clk.t += 600                             # past the settle window: lines are rated again
    w.feed(TIMEOUT, ts=clk.t - 5)
    assert w.rate(15) == 1 / 15


def test_series_keeps_empty_buckets_so_a_chart_shows_the_quiet_too():
    clk = Clock(t=3600.0 * 10)
    w = gpupv.DxgWatch(now=clk)
    w.feed(TIMEOUT, ts=clk.t - 500)
    w.feed(ORPHAN, ts=clk.t - 490)
    w.feed(WARN, ts=clk.t - 100)
    ser = w.series(clk.t - 600, clk.t, 300)
    assert [b["n"] for b in ser] == [2, 0] and [b["warn"] for b in ser] == [0, 1]


def test_a_day_old_line_falls_out_of_the_window_but_not_out_of_the_boot_total():
    clk = Clock()
    w = gpupv.DxgWatch(keep_seconds=100, now=clk)
    w.feed(TIMEOUT, ts=clk.t - 500)
    w.feed(TIMEOUT, ts=clk.t)
    assert w.count(60) == 1 and w.snapshot()["since_boot"] == 2


# ----------------------------------------------------------------- stream
ROW = "{i}, NVIDIA GeForce RTX 3090, 24576, {used}, 3129, 5, 41, 25.81, 250.00, 210, 405, 0, 0x0000000000000001, 4, 16"


def parse_rows(text):
    out = []
    for line in text.splitlines():
        p = [x.strip() for x in line.split(",")]
        out.append({"index": int(p[0]), "used": int(p[3])})
    return out


def key(line):
    try:
        return int(line.split(",")[0])
    except ValueError:
        return None


def test_lines_are_grouped_into_samples_when_the_first_gpu_comes_round_again():
    clk = Clock()
    s = gpupv.SmiStream(["x"], parse_rows, key, interval=5, now=clk, popen=None)
    s.feed_lines([ROW.format(i=0, used=100), ROW.format(i=1, used=200),
                  ROW.format(i=0, used=110), ROW.format(i=1, used=210)])
    sample, age = s.latest()
    assert [g["used"] for g in sample] == [110, 210]
    assert age == 0


def test_a_late_sample_is_recorded_as_latency_not_killed():
    clk = Clock()
    s = gpupv.SmiStream(["x"], parse_rows, key, interval=5, now=clk, popen=None)

    def lines():
        yield ROW.format(i=0, used=1); yield ROW.format(i=1, used=1)
        clk.t += 5                                   # on time
        yield ROW.format(i=0, used=2); yield ROW.format(i=1, used=2)
        clk.t += 17                                  # 12 s late
        yield ROW.format(i=0, used=3); yield ROW.format(i=1, used=3)
        clk.t += 5
        yield ROW.format(i=0, used=4)                # the open group is published at the end
    s.feed_lines(lines())
    assert s.worst_latency() == 12
    assert s.latency() in (0, 12)                    # median of [0, 12, 0]: 0
    sample, _ = s.latest()
    assert sample[0]["used"] == 4
    assert s.restarts == 0


def test_dmon_header_lines_are_skipped():
    clk = Clock()
    seen = []
    s = gpupv.SmiStream(["x"], lambda t: seen.append(t) or {"ok": 1},
                        lambda l: int(l.split()[0]) if l.split() and l.split()[0].isdigit() else None,
                        interval=5, now=clk, popen=None)
    s.feed_lines(["# gpu  rxpci  txpci ", "# Idx   MB/s   MB/s ", "    0      0      0 ", "    1    118      5 ",
                  "    0      0      0 "])
    assert seen == ["    0      0      0 \n    1    118      5 ", "    0      0      0 "]


# ---------------------------------------------------------------- verdict
def test_the_verdict_is_quiet_on_a_healthy_link():
    state, reasons = gpupv.pv_state(0.0, 0, 2.0, 0.0, since_boot=0)
    assert state == "ok" and reasons == []


def test_the_verdict_fires_on_each_number_it_names():
    state, reasons = gpupv.pv_state(3.4, 0, 2.0, 0.1, since_boot=203)
    assert state == "degraded" and [r["rule"] for r in reasons] == ["gpu_pv_errors"]
    assert reasons[0]["numbers"] == {"per_min": 3.4, "since_boot": 203}

    state, reasons = gpupv.pv_state(39.0, 0, 2.0, 0.1)
    assert state == "critical" and reasons[0]["severity"] == "critical"

    state, reasons = gpupv.pv_state(0.0, 0, 75.0, None)
    assert state == "critical" and reasons[0]["rule"] == "gpu_pv_stale"

    state, reasons = gpupv.pv_state(0.0, 1, 1.0, 0.0)
    assert state == "critical" and reasons[0]["rule"] == "gpu_pv_warning"

    state, reasons = gpupv.pv_state(0.5, 0, 1.0, 6.0)
    assert state == "degraded" and reasons[0]["rule"] == "gpu_pv_latency"


def test_health_carries_the_pv_reasons_to_the_gpus_page():
    pv = {"state": "degraded", "reasons": gpupv.pv_state(3.0, 0, 1.0, 0.0, since_boot=50)[1]}
    rep = health.health({"requests": {"total": 0, "ok": 0, "failed": 0, "aborted": 0, "fallback": 0,
                                      "capped": 0, "empty": 0}}, [], [], [], pv=pv)
    rules = {r["rule"]: r for r in rep["reasons"]}
    assert rep["state"] == "degraded" and "gpu_pv_errors" in rules
    assert rules["gpu_pv_errors"]["page"] == "gpus" and rules["gpu_pv_errors"]["numbers"]["since_boot"] == 50
    recs = health.recommendations(rep["reasons"])
    assert recs and "pnputil" in recs[0]["recommendation"]


def test_pv_samples_persist_and_bucket():
    import time
    st = telemetry.Store(":memory:")
    t0 = (int(time.time()) // 600) * 600 - 1200          # recent: the hourly pruner keeps 8 days
    for i in range(10):
        st.add_pv_sample(t0 + i * 60, dxg=i, warn=1 if i == 3 else 0, smi_age=2.0, smi_latency=0.5 * i, state="ok")
    ser = st.pv_series(t0, t0 + 600, 300)
    assert [b["dxg"] for b in ser] == [sum(range(5)), sum(range(5, 10))]
    assert ser[0]["warn"] == 1 and ser[1]["smi_latency"] == 4.5
    summ = st.pv_summary(t0, t0 + 600)
    assert summ["dxg"] == 45 and summ["warn"] == 1 and summ["minutes"] == 10


def test_model_load_probe_noise_is_counted_but_not_rated():
    """2026-12-05: a builder A/B swapping two models per task logged ~7 escape -22 lines
    a minute and nothing else; that alone read as a degrading link and armed a reset."""
    clk = Clock()
    w = gpupv.DxgWatch(now=clk)
    for i in range(300):                     # 20/min of pure probe noise over 15 min
        w.feed("misc dxg: dxgk: dxgkio_escape: Ioctl failed: -22", ts=clk.t - 900 + i * 3)
    assert w.rate(15) == 0
    snap = w.snapshot()
    assert snap["probe_15m"] == 300 and snap["kinds_24h"]["probe"] == 300
    state, reasons = gpupv.pv_state(w.rate(15), 0, 1.0, 0.05)
    assert state == "ok" and not reasons
    for i in range(45):                      # the freeze signature still fires
        w.feed(TIMEOUT, ts=clk.t - 600 + i * 10)
    assert w.rate(15) == 3.0
    assert gpupv.pv_state(w.rate(15), 0, 1.0, 0.05)[0] == "degraded"


def test_stale_device_handles_are_rated():
    clk = Clock()
    w = gpupv.DxgWatch(now=clk)
    for i in range(60):
        w.feed("misc dxg: dxgk: dxgkio_escape: Ioctl failed: -19", ts=clk.t - 900 + i * 15)
    assert w.rate(15) == 4.0
