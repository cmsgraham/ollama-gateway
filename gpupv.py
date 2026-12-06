"""The host GPU link, watched without hurting it (GW-GPU-030..036).

Under WSL2 every CUDA call, and every nvidia-smi query, crosses the GPU
paravirtualization bridge (guest dxgkrnl -> vmbus -> host dxgkrnl -> the
NVIDIA driver). On 2026-10-05 the host froze after that bridge had been
degrading for four and a half hours. The guest kernel had been saying so the
whole time:

    misc dxg: dxgk: dxgvmb_send_sync_msg: wait_for_completion failed: fffffe00
    misc dxg: dxgk: process_completion_packet: did not find packet to complete
    misc dxg: dxgk: dxgkio_query_adapter_info: Ioctl failed: -512

The first line is a guest process that gave up (or was killed) while waiting
for the host; the second is the host's answer arriving after nobody was left
to take it; the third is an nvidia-smi query aborted mid-call (-512 is
ERESTARTSYS: a signal). The gateway produced most of them itself: it ran two
nvidia-smi processes every five seconds with a six-second timeout and killed
whichever was late, 941 times in the worst hour. The upstream report
(microsoft/WSL#41701) measured the degradation as HOST state that survives
`wsl --shutdown` and clears only with a GPU device restart or a reboot.

So this module does two things, both stdlib:

* `SmiStream` keeps ONE nvidia-smi process alive in streaming mode (`-l N`)
  and reads whatever it prints, whenever it prints it. Nothing is killed for
  being slow; a late sample is recorded as latency, which is the signal. The
  process is restarted only after it has said nothing for `restart_after`
  seconds, and that restart is an event, not routine.
* `DxgWatch` follows the kernel journal for `misc dxg` lines and the dxgkrnl
  WARNING traces, keeps a day of timestamps, and reports rates. Together with
  the sampler's latency this gives `pv_state()`, a deterministic verdict with
  the numbers that produced it, so the dashboard and agent-ci's watchdog can
  act hours before a freeze instead of after one.

    python3 -m pytest tests/test_gpupv.py -q
"""
from __future__ import annotations

import collections
import re
import subprocess
import threading
import time

#: dxg errors per minute, sustained over the window, that mean the host link is
#: degrading. Healthy days produce none at all; the freeze day ran at 3.4/min in
#: its first hour and 39/min two hours later.
PV_WINDOW_MIN = 15
DXG_WARN_PER_MIN = 2.0
DXG_CRIT_PER_MIN = 20.0
#: a kernel WARNING from dxgkrnl (a driver bug hit) is never routine
DXG_WARNING_CRIT = 1
#: nvidia-smi normally answers within the tick; a median of this many seconds
#: late means the host is answering slowly
SMI_LATENCY_WARN_S = 5.0
#: no sample at all for this long: the host is not answering
SMI_STALE_CRIT_S = 60.0
#: an nvidia-smi process that printed nothing for this long is restarted — the
#: only time this module ends a process
SMI_RESTART_AFTER_S = 300.0
KEEP_SECONDS = 24 * 3600
#: dxg lines in the first minutes of uptime are the guest driver probing the
#: adapter (`query_adapter_info` -22/-2, `reserve_gpu_va` -75): 151 on the
#: 2026-10-05 10:50 boot, 33 on the 17:33 boot, none after. They count toward
#: the boot total but not the rate, or every boot reads as a degrading link.
#: WARNING traces are never settled away.
BOOT_SETTLE_S = 300

_DXG_LINE = re.compile(r"misc dxg: dxgk: (?P<fn>[A-Za-z_0-9]+): (?P<what>.*)")
_WARN_LINE = re.compile(r"WARNING: CPU: .* at drivers/hv/dxgkrnl/")

KINDS = ("timeout", "orphan", "nvml", "nodev", "alloc", "other", "probe", "warning")
#: kinds that are counted and shown but never rated (see classify)
UNRATED = ("warning", "probe")
_ERRNO = re.compile(r"Ioctl failed: (-\d+)")
#: probe noise: an adapter query/escape refused as invalid or absent (-22/-2) and a
#: GPU VA reservation refused (-75), logged around every GPU discovery and model
#: load. The 2026-10-05 research calls them "the usual probe noise"; the freeze
#: signature was timeouts, orphans and queries aborted mid-call (-512). Counting
#: them made every model swap read as a degrading link: on 2026-12-05 a builder
#: A/B swapping two models per task tripped the reset rule with nothing else in
#: the journal. (fn -> errnos)
_PROBE = {"dxgkio_query_adapter_info": ("-22", "-2"), "dxgkio_escape": ("-22", "-2"),
          "dxgkio_is_feature_enabled": ("-22", "-2"), "dxgkio_reserve_gpu_va": ("-75",)}


def classify(msg):
    """One of KINDS for a kernel line, or None when it is not a dxg line.

    timeout: a wait on the host ended by a signal/timeout (fffffe00 / -512);
    orphan: the host answered after the waiter was gone; nvml: an aborted
    adapter query/escape (nvidia-smi's path); nodev: an ioctl on a device that is
    gone (-19, stale handles); alloc: an allocation or queue creation the host
    refused; probe: the -22/-2/-75 noise of every discovery and model load (not
    rated); warning: a dxgkrnl WARNING trace header."""
    if _WARN_LINE.search(msg):
        return "warning"
    m = _DXG_LINE.search(msg)
    if not m:
        return None
    fn, what = m.group("fn"), m.group("what")
    e = _ERRNO.search(what)
    errno = e.group(1) if e else None
    if errno is not None and errno in _PROBE.get(fn, ()):
        return "probe"
    if errno == "-19":
        # no such device: this process holds GPU handles from before a device restart
        # (2026-12-05: nvidia-smi started in a boot that raced the reset). Rated: a
        # process that cannot reach the GPU is real trouble, even if the host is fine.
        return "nodev"
    if fn == "process_completion_packet":
        return "orphan"
    if fn in ("dxgkio_query_adapter_info", "dxgkio_escape", "dxgkio_is_feature_enabled"):
        return "nvml"
    if fn in ("create_existing_sysmem", "create_local_allocations", "dxgkio_create_allocation",
              "dxgvmb_send_create_allocation", "dxgvmb_send_create_hwqueue", "dxgkio_create_hwqueue",
              "dxgkio_make_resident", "dxgkio_reserve_gpu_va", "dxgkio_map_gpu_va") or "-12" in what:
        return "alloc"
    if "fffffe00" in what or "-512" in what:
        return "timeout"
    return "other"


class DxgWatch:
    """Counts of dxg kernel lines over time. Feed it lines (with a unix ts) from
    the kernel journal; ask it for rates."""

    def __init__(self, keep_seconds=KEEP_SECONDS, now=time.time):
        self._now = now
        self._keep = keep_seconds
        self._lock = threading.Lock()
        self._events = collections.deque()      # (ts, kind)
        self.total = collections.Counter()      # since this process started following
        self.boot_total = 0                     # backfilled count since boot, before following
        self.boot_at = None
        self.boot_settle = 0                    # lines inside BOOT_SETTLE_S of boot: not rated
        self.last_at = None

    def feed(self, msg, ts=None):
        kind = classify(msg)
        if kind is None:
            return None
        ts = ts if ts is not None else self._now()
        with self._lock:
            self.total[kind] += 1
            self.last_at = max(self.last_at or 0, ts)
            if kind != "warning" and self.boot_at is not None and ts < self.boot_at + BOOT_SETTLE_S:
                self.boot_settle += 1
                return kind
            self._events.append((ts, kind))
            cutoff = self._now() - self._keep
            while self._events and self._events[0][0] < cutoff:
                self._events.popleft()
        return kind

    def count(self, minutes, kinds=None):
        since = self._now() - minutes * 60
        with self._lock:
            return sum(1 for ts, k in self._events if ts >= since and (kinds is None or k in kinds))

    def rate(self, minutes=PV_WINDOW_MIN, kinds=None):
        """Lines per minute over the last `minutes` (warnings excluded unless asked)."""
        kinds = kinds if kinds is not None else [k for k in KINDS if k not in UNRATED]
        return self.count(minutes, kinds) / float(minutes)

    def series(self, since, until, step):
        """[{t, n, warn}] per bucket of `step` seconds, oldest first, empty buckets kept."""
        buckets = {}
        with self._lock:
            for ts, k in self._events:
                if since <= ts < until:
                    b = int(ts // step) * step
                    cur = buckets.setdefault(b, [0, 0])
                    cur[1 if k == "warning" else 0] += 1
        out = []
        b = int(since // step) * step
        while b < until:
            n, w = buckets.get(b, (0, 0))
            out.append({"t": b, "n": n, "warn": w})
            b += step
        return out

    def snapshot(self):
        with self._lock:
            kinds = collections.Counter(k for _, k in self._events)
        return {"per_min_15m": round(self.rate(PV_WINDOW_MIN), 2),
                "per_min_60m": round(self.rate(60), 2),
                "count_15m": self.count(PV_WINDOW_MIN),
                "count_24h": sum(kinds.values()),
                "warnings_15m": self.count(PV_WINDOW_MIN, ("warning",)),
                "probe_15m": self.count(PV_WINDOW_MIN, ("probe",)),
                "kinds_24h": dict(kinds),
                "since_boot": self.boot_total + sum(self.total.values()),
                "boot_settle": self.boot_settle,
                "last_at": self.last_at}


class SmiStream:
    """One long-lived `nvidia-smi ... -l interval` (or `dmon -d interval`) process.

    `parse(text_block)` turns a group of lines into a sample; `group_key(line)`
    returns the GPU index of a line so consecutive lines can be grouped into
    one sample (a new sample starts when the first GPU's index comes round
    again). The reader thread never kills the process for being late: lateness
    is recorded. Only `restart_after` seconds of total silence end it."""

    def __init__(self, args, parse, group_key, interval=5, restart_after=SMI_RESTART_AFTER_S,
                 on_restart=None, popen=subprocess.Popen, now=time.time, name="nvidia-smi"):
        self.args = args
        self.parse = parse
        self.group_key = group_key
        self.interval = interval
        self.restart_after = restart_after
        self.on_restart = on_restart
        self._popen = popen
        self._now = now
        self.name = name
        self._lock = threading.Lock()
        self._latest = None          # parsed sample
        self._latest_at = None       # arrival time
        self._lat = collections.deque(maxlen=180)   # (arrival, latency_s) of recent samples
        self._proc = None
        self._last_line_at = None
        self.restarts = 0
        self._stop = False

    # -------------------------------------------------------------- feeding
    def feed_lines(self, lines):
        """Group raw lines into samples. Shared by the reader thread and the tests."""
        buf, first = [], None
        for line in lines:
            if self._stop:
                break
            now = self._now()
            self._last_line_at = now
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            key = self.group_key(line)
            if key is None:
                continue
            if first is None:
                first = key
            elif key == first and buf:
                self._publish(buf, now)
                buf = []
            buf.append(line)
        if buf:
            self._publish(buf, self._now())

    def _publish(self, lines, now):
        try:
            sample = self.parse("\n".join(lines))
        except Exception:
            return
        if not sample:
            return
        with self._lock:
            prev = self._latest_at
            self._latest, self._latest_at = sample, now
            if prev is not None:
                self._lat.append((now, max(0.0, (now - prev) - self.interval)))

    # ------------------------------------------------------------- reading
    def latest(self):
        """(sample or None, age_s or None)"""
        with self._lock:
            if self._latest_at is None:
                return None, None
            return self._latest, self._now() - self._latest_at

    def latency(self, minutes=PV_WINDOW_MIN):
        """Median seconds of lateness over the last `minutes`; None without samples."""
        since = self._now() - minutes * 60
        with self._lock:
            vals = sorted(l for t, l in self._lat if t >= since)
        if not vals:
            return None
        return vals[len(vals) // 2]

    def worst_latency(self, minutes=PV_WINDOW_MIN):
        since = self._now() - minutes * 60
        with self._lock:
            vals = [l for t, l in self._lat if t >= since]
        return max(vals) if vals else None

    # ------------------------------------------------------------- running
    def start(self):
        threading.Thread(target=self._run, daemon=True, name=f"smi-{self.name}").start()
        return self

    def stop(self):
        self._stop = True
        p = self._proc
        if p is not None:
            try:
                p.terminate()
            except Exception:
                pass

    def _run(self):
        while not self._stop:
            try:
                self._proc = self._popen(self.args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                         text=True, bufsize=1)
            except Exception:
                time.sleep(30)
                continue
            self._last_line_at = self._now()
            watchdog = threading.Thread(target=self._silence_guard, args=(self._proc,), daemon=True)
            watchdog.start()
            try:
                self.feed_lines(self._proc.stdout)
            except Exception:
                pass
            try:
                self._proc.wait(timeout=5)
            except Exception:
                pass
            if not self._stop:
                time.sleep(5)

    def _silence_guard(self, proc):
        """Ends the process only after `restart_after` seconds without a line.
        A slow answer is left to arrive; this catches a process that will never
        answer again (the host link is gone) so a fresh one can try."""
        while not self._stop and proc.poll() is None:
            time.sleep(5)
            last = self._last_line_at or self._now()
            if self._now() - last > self.restart_after:
                self.restarts += 1
                if self.on_restart:
                    try:
                        self.on_restart(self.name, self._now() - last)
                    except Exception:
                        pass
                try:
                    proc.terminate()
                except Exception:
                    pass
                return


# ------------------------------------------------------------ the verdict
def pv_state(dxg_per_min, warnings, smi_age_s, smi_latency_s, since_boot=0):
    """('ok'|'degraded'|'critical', [reasons]) from the measured numbers.

    Each reason carries the numbers that fired it, in the health.py style, so
    the dashboard can say why and a reader can check the claim."""
    reasons = []
    if smi_age_s is not None and smi_age_s >= SMI_STALE_CRIT_S:
        reasons.append({"rule": "gpu_pv_stale", "severity": "critical",
                        "message": f"nvidia-smi has not answered for {smi_age_s:.0f} s: the host GPU driver is not "
                                   f"responding to the guest",
                        "numbers": {"age_s": round(smi_age_s, 1)}})
    if warnings and warnings >= DXG_WARNING_CRIT:
        reasons.append({"rule": "gpu_pv_warning", "severity": "critical",
                        "message": f"{warnings} dxgkrnl kernel WARNING trace(s) in {PV_WINDOW_MIN} min: the guest GPU "
                                   f"driver hit a bug path",
                        "numbers": {"warnings_15m": warnings}})
    if dxg_per_min is not None and dxg_per_min >= DXG_CRIT_PER_MIN:
        reasons.append({"rule": "gpu_pv_errors", "severity": "critical",
                        "message": f"GPU-PV link failing: {dxg_per_min:.1f} dxg errors/min over {PV_WINDOW_MIN} min "
                                   f"({since_boot} since boot); the 2026-10-05 freeze followed this rate",
                        "numbers": {"per_min": round(dxg_per_min, 2), "since_boot": since_boot}})
    elif dxg_per_min is not None and dxg_per_min >= DXG_WARN_PER_MIN:
        reasons.append({"rule": "gpu_pv_errors", "severity": "warning",
                        "message": f"GPU-PV link degrading: {dxg_per_min:.1f} dxg errors/min over {PV_WINDOW_MIN} min "
                                   f"({since_boot} since boot); host-side state that survives wsl --shutdown",
                        "numbers": {"per_min": round(dxg_per_min, 2), "since_boot": since_boot}})
    if smi_latency_s is not None and smi_latency_s >= SMI_LATENCY_WARN_S:
        reasons.append({"rule": "gpu_pv_latency", "severity": "warning",
                        "message": f"nvidia-smi answers {smi_latency_s:.1f} s late (median over {PV_WINDOW_MIN} min): "
                                   f"the host GPU driver is slow to answer the guest",
                        "numbers": {"latency_s": round(smi_latency_s, 1)}})
    sev = {"critical": 2, "warning": 1}
    worst = max((sev[r["severity"]] for r in reasons), default=0)
    return ("ok", "degraded", "critical")[worst], reasons


RECOMMENDATION = ("the degradation lives in the host GPU driver and survives wsl --shutdown; at the next "
                  "task boundary run the host GPU reset (wsl --shutdown, pnputil /restart-device on both "
                  "GPUs, restart the distro) — microsoft/WSL#41701")
