"""GPU leases: the gateway as the single arbiter of the two GPUs (2026-10-19).

Ollama is not the only program that wants VRAM on this box (the voice lab's PyTorch
TTS workers were the first). Ollama's scheduler sees another process's memory only
once it is allocated (it re-reads the driver's free memory before each load and keeps
OLLAMA_GPU_OVERHEAD back); it has no way to hear about memory that is about to be
taken. Two loads racing into the same card at 92-95% VRAM is the pattern that preceded
the 2026-10-05 host freeze. So every GPU user goes through the gateway:

- An external program asks for a LEASE (card, MB, ttl, purpose) before it loads and
  renews it while resident; a lease that is not renewed expires. Standard lease
  semantics (a reservation with a heartbeat, as in etcd/Consul sessions or a
  Kubernetes extended resource), granted by admission control against a per-card
  budget instead of first-come allocation.
- ONE load at a time across both cards (the load gate): an Ollama load and an external
  load never overlap. A granted lease holds the gate until the client confirms it has
  loaded (or LOAD_TIMEOUT_S passes); an Ollama load holds it until the model shows in
  /api/ps or its request ends.
- The budget per card is `cap_frac * total - used - outstanding leases`, where
  outstanding = what a lease reserved and has not allocated yet (mb - used_mb the
  client reports). cap_frac defaults to 0.90, the hard headroom.
- To make room for a lease the gateway unloads IDLE Ollama models (never one that is
  generating or queued), not-kept-warm ones first.
- While leases exist, an Ollama load whose size (from its last placement in the
  journal) does not fit the budget is held: idle Ollama models are unloaded first, then
  the leases on that card are asked to yield (the renew answer carries
  `revoke_requested`; the client unloads when it is idle), and after `wait_s` the
  request is refused with 503 `gpu_leased`. With no leases nothing changes for Ollama.

Everything here is driven by callables so it can be tested without a GPU:
    gpus()          -> [{"index", "total", "used", "sample_t"}]   (MiB, wall time of the sample)
    loaded()        -> [{"name", "vram"}]                         (Ollama /api/ps, bytes)
    need_for(model) -> {"total_mib", "cards"} | None              (its last placement)
    busy_models()   -> set of model names generating or queued
    unload(model)   -> bool
    kept_warm()     -> set of model names the gateway keeps warm on purpose

    python3 -m pytest tests/test_gpulease.py -q
"""
from __future__ import annotations

import secrets
import threading
import time

CAP_FRAC = 0.90            # planned use per card never above this share of its VRAM
TTL_DEFAULT_S = 60
TTL_MIN_S, TTL_MAX_S = 10, 900
WAIT_MAX_S = 300
LOAD_TIMEOUT_S = 180       # a granted lease holds the load gate at most this long unconfirmed
OLLAMA_GATE_MAX_S = 900    # backstop for an Ollama load ticket nobody released
FRESH_SAMPLE_WAIT_S = 15   # after an unload, wait this long at most for a newer nvidia-smi sample
MIN_MB = 64


class GpuBusy(Exception):
    """The GPUs cannot take this load now. `reason` is a stable word, `detail` the numbers."""

    def __init__(self, message, reason="gpu_busy", detail=None):
        super().__init__(message)
        self.reason = reason
        self.detail = detail or {}


class LoadTicket:
    """Holds the load gate for one Ollama load. release() is idempotent."""

    def __init__(self, arb, model, who):
        self.arb, self.model, self.who = arb, model, who
        self.released = False

    def release(self):
        if not self.released:
            self.released = True
            self.arb._release_ticket(self)


class GpuArbiter:
    def __init__(self, gpus, loaded, need_for, busy_models, unload, kept_warm=lambda: set(),
                 emit=None, store=None, cap_frac=CAP_FRAC, load_timeout_s=LOAD_TIMEOUT_S,
                 fresh_sample_wait_s=FRESH_SAMPLE_WAIT_S, clock=time.time):
        self._gpus, self._loaded, self._need_for = gpus, loaded, need_for
        self._busy_models, self._unload, self._kept_warm = busy_models, unload, kept_warm
        self._emit_fn, self._store_fn = emit, store
        self.cap_frac = cap_frac
        self.load_timeout_s = load_timeout_s
        self.fresh_sample_wait_s = fresh_sample_wait_s
        self.clock = clock
        self._cv = threading.Condition()
        self._leases = {}
        self._gate = None            # {"kind": "lease"|"ollama"|"evict", "who", "since", ...}
        self._waiting_ollama = 0
        self.counters = {"granted": 0, "refused": 0, "expired": 0, "released": 0, "evicted": 0,
                         "ollama_held": 0, "ollama_refused": 0, "revoke_requests": 0}

    # ------------------------------------------------------------------ plumbing
    def _emit(self, type, message, severity="info", **meta):
        if self._emit_fn:
            try:
                self._emit_fn(type, message, severity, meta)
            except Exception:
                pass

    def _store(self, lease, end_reason=None, detail=None):
        if self._store_fn:
            try:
                self._store_fn(dict(lease), end_reason, detail)
            except Exception:
                pass

    def _cards(self):
        try:
            rows = self._gpus() or []
        except Exception:
            rows = []
        return {int(g["index"]): g for g in rows
                if g.get("index") is not None and g.get("total") and g.get("used") is not None}

    def _outstanding(self, card, exclude=None):
        """MiB leases on `card` reserved and have not allocated yet (caller holds the lock)."""
        tot = 0
        for l in self._leases.values():
            if l["gpu"] != card or l["id"] == exclude or l["state"] not in ("loading", "held"):
                continue
            tot += max(0, l["mb"] - int(l.get("used_mb") or 0))
        return tot

    def _leased(self, card):
        return sum(l["mb"] for l in self._leases.values() if l["gpu"] == card and l["state"] in ("loading", "held"))

    def _budgets(self, cards, exclude=None):
        """{card: plannable MiB} = cap - used - outstanding leases (caller holds the lock)."""
        return {i: int(self.cap_frac * g["total"]) - int(g["used"]) - self._outstanding(i, exclude)
                for i, g in cards.items()}

    def _card_detail(self, card, cards, exclude=None):
        g = cards.get(card) or {}
        cap = int(self.cap_frac * g["total"]) if g.get("total") else None
        return {"gpu": card, "total_mb": g.get("total"), "used_mb": g.get("used"), "cap_mb": cap,
                "cap_frac": self.cap_frac, "leased_mb": self._leased(card),
                "outstanding_mb": self._outstanding(card, exclude),
                "budget_mb": (cap - int(g["used"]) - self._outstanding(card, exclude)) if cap is not None else None}

    @staticmethod
    def _public(lease):
        return {k: v for k, v in lease.items() if not k.startswith("_")}

    def _set_gate(self, gate):
        self._gate = gate
        self._cv.notify_all()

    # ------------------------------------------------------------------ status
    def status(self):
        cards = self._cards()
        now = self.clock()
        with self._cv:
            leases = [dict(self._public(l), age_s=round(now - l["requested_at"], 1),
                           expires_in_s=round(l["expires_at"] - now, 1) if l.get("expires_at") else None)
                      for l in sorted(self._leases.values(), key=lambda x: x["requested_at"])]
            budgets = self._budgets(cards)
            card_rows = [dict(self._card_detail(i, cards), budget_mb=budgets[i],
                              sample_age_s=round(now - g["sample_t"], 1) if g.get("sample_t") else None)
                         for i, g in sorted(cards.items())]
            gate = dict(self._gate, held_s=round(now - self._gate["since"], 1)) if self._gate else None
            gate = {k: v for k, v in gate.items() if k != "ticket"} if gate else None
            return {"cap_frac": self.cap_frac, "leases": leases, "cards": card_rows, "gate": gate,
                    "waiting_ollama_loads": self._waiting_ollama, "counters": dict(self.counters),
                    "load_timeout_s": self.load_timeout_s}

    def has_leases(self):
        with self._cv:
            return bool(self._leases)

    # ------------------------------------------------------------------ housekeeping
    def tick(self):
        """Expire unrenewed leases, end an unconfirmed load after load_timeout_s, drop a
        forgotten Ollama ticket. Called on every operation and by the gateway's sampler."""
        now = self.clock()
        ended = []
        with self._cv:
            for lid, l in list(self._leases.items()):
                if l["state"] in ("loading", "held") and l.get("expires_at") and now > l["expires_at"]:
                    self._leases.pop(lid)
                    l.update(state="ended", ended_at=now, end_reason="expired")
                    if self._gate and self._gate.get("lease_id") == lid:
                        self._set_gate(None)
                    self.counters["expired"] += 1
                    ended.append(l)
                elif l["state"] == "loading" and now - l["granted_at"] > self.load_timeout_s:
                    l.update(state="held", loaded_at=now, load_confirmed=False)
                    if self._gate and self._gate.get("lease_id") == lid:
                        self._set_gate(None)
                    self._emit("gpu.lease_load_unconfirmed",
                               f"lease {lid} ({l['client']}) did not confirm its load in {self.load_timeout_s}s; "
                               f"the load gate was released", "warning", lease=lid, client=l["client"])
                    self._store(l)
            if self._gate and self._gate["kind"] == "ollama" and now - self._gate["since"] > OLLAMA_GATE_MAX_S:
                self._emit("gpu.load_gate_reset", f"Ollama load of {self._gate.get('model')} held the load gate "
                           f"over {OLLAMA_GATE_MAX_S}s; released", "warning")
                t = self._gate.get("ticket")
                if t:
                    t.released = True
                self._set_gate(None)
            if ended:
                self._cv.notify_all()
        for l in ended:
            self._store(l, "expired")
            self._emit("gpu.lease_expired", f"lease {l['id']} ({l['client']}, GPU {l['gpu']}, {l['mb']} MB) "
                       f"expired: not renewed", "warning", lease=l["id"], client=l["client"], gpu=l["gpu"])

    # ------------------------------------------------------------------ external leases
    def acquire(self, client, gpu, mb, ttl_s=None, purpose="", wait_s=30, resident=False):
        """Reserve `mb` MiB on card `gpu` for `client`. Blocks up to `wait_s` for room and
        for the load gate. Returns the lease (state "loading": the client may load now and
        must renew with loaded=true when done; "held" for resident=True, i.e. memory that
        is already allocated and only needs registering, e.g. after a gateway restart).
        Raises ValueError for a bad request, GpuBusy when it cannot be granted in time."""
        client = str(client or "").strip()[:64]
        if not client:
            raise ValueError("client is required")
        try:
            gpu, mb = int(gpu), int(mb)
        except (TypeError, ValueError):
            raise ValueError("gpu and mb must be integers")
        ttl = int(ttl_s or TTL_DEFAULT_S)
        ttl = max(TTL_MIN_S, min(TTL_MAX_S, ttl))
        try:
            wait_s = max(0.0, min(float(WAIT_MAX_S), float(wait_s or 0)))
        except (TypeError, ValueError):
            raise ValueError("wait_s must be a number")
        cards = self._cards()
        if not cards:
            raise GpuBusy("GPU state unknown: the gateway has no recent nvidia-smi sample", "gpu_state_unknown")
        if gpu not in cards:
            raise ValueError(f"no GPU {gpu}; cards: {sorted(cards)}")
        if mb < MIN_MB or mb > cards[gpu]["total"]:
            raise ValueError(f"mb must be between {MIN_MB} and {cards[gpu]['total']}")
        now = self.clock()
        lease = {"id": secrets.token_hex(6), "client": client, "gpu": gpu, "mb": mb,
                 "purpose": str(purpose or "")[:200], "state": "pending", "ttl_s": ttl,
                 "requested_at": now, "granted_at": None, "loaded_at": None, "renewed_at": None,
                 "expires_at": None, "used_mb": None, "resident": bool(resident), "evicted": [],
                 "revoke_requested": False, "revoke_reason": None}
        lid = lease["id"]
        with self._cv:
            self._leases[lid] = lease
        if resident:
            with self._cv:
                lease.update(state="held", granted_at=now, loaded_at=now, renewed_at=now, expires_at=now + ttl,
                             used_mb=mb)
                self.counters["granted"] += 1
                pub = self._public(lease)
            self._store(lease)
            self._emit("gpu.lease_granted", f"{client} registered {mb} MB already resident on GPU {gpu}"
                       + (f" ({lease['purpose']})" if lease["purpose"] else ""), lease=lid, client=client, gpu=gpu,
                       mb=mb, resident=True)
            return dict(pub)
        deadline = now + wait_s
        failed = set()
        detail = {}
        try:
            while True:
                self.tick()
                cards = self._cards()
                with self._cv:
                    gate = self._gate
                    budget = self._budgets(cards, exclude=lid).get(gpu) if cards else None
                    detail = self._card_detail(gpu, cards, exclude=lid) if gpu in cards else {}
                    if gate is None and budget is not None and budget >= mb:
                        t = self.clock()
                        lease.update(state="loading", granted_at=t, renewed_at=t, expires_at=t + ttl)
                        self._set_gate({"kind": "lease", "lease_id": lid, "who": client, "gpu": gpu, "since": t})
                        self.counters["granted"] += 1
                        pub = dict(self._public(lease))
                        break
                if gate is None and budget is not None and budget < mb:
                    # retried every pass: a model generating now may be idle on the next one
                    freed = self._make_room(gpu, mb - budget, exclude=failed, why=f"lease for {client} ({mb} MB)",
                                            failed=failed)
                    if freed:
                        lease["evicted"] = lease["evicted"] + freed
                        continue
                if self.clock() >= deadline:
                    busy = sorted(self._safe(self._busy_models, set()))
                    if budget is None:
                        msg, reason = "GPU state unknown: no recent nvidia-smi sample", "gpu_state_unknown"
                    elif gate is not None:
                        msg = (f"another load is in progress ({gate['kind']}: {gate.get('model') or gate.get('who')}); "
                               f"waited {wait_s:.0f}s")
                        reason = "load_in_progress"
                    else:
                        msg = (f"GPU {gpu}: {mb} MB requested, {max(0, budget)} MB plannable "
                               f"(used {detail.get('used_mb')} + leases outstanding {detail.get('outstanding_mb')} "
                               f"of a {detail.get('cap_mb')} MB cap = {int(self.cap_frac * 100)}% of "
                               f"{detail.get('total_mb')})"
                               + (f"; Ollama models in use: {', '.join(busy)}" if busy else "")
                               + (f"; unloaded idle: {', '.join(lease['evicted'])}" if lease["evicted"] else ""))
                        reason = "no_room"
                    raise GpuBusy(msg, reason, dict(detail, need_mb=mb, busy_models=busy, evicted=lease["evicted"]))
                with self._cv:
                    self._cv.wait(max(0.05, min(1.0, deadline - self.clock())))
        except GpuBusy as e:
            with self._cv:
                self._leases.pop(lid, None)
                self.counters["refused"] += 1
            lease.update(state="refused", ended_at=self.clock(), end_reason="refused")
            self._store(lease, "refused", {"message": str(e), "reason": e.reason, **e.detail})
            self._emit("gpu.lease_refused", f"{client}: {e}", "warning", lease=lid, client=client, gpu=gpu, mb=mb,
                       reason=e.reason)
            raise
        except BaseException:
            with self._cv:
                self._leases.pop(lid, None)
            raise
        self._store(lease)
        self._emit("gpu.lease_granted", f"{client} leased {mb} MB on GPU {gpu}"
                   + (f" ({lease['purpose']})" if lease["purpose"] else "")
                   + (f"; unloaded idle {', '.join(lease['evicted'])} to make room" if lease["evicted"] else ""),
                   lease=lid, client=client, gpu=gpu, mb=mb, evicted=lease["evicted"])
        return pub

    def renew(self, lid, used_mb=None, loaded=False):
        """Extend a lease by its ttl. loaded=True confirms the load (frees the load gate);
        used_mb is the client's own measure of what it holds. None = unknown lease."""
        now = self.clock()
        confirmed = False
        with self._cv:
            l = self._leases.get(lid)
            if not l or l["state"] not in ("loading", "held"):
                return None
            l["renewed_at"] = now
            l["expires_at"] = now + l["ttl_s"]
            if used_mb is not None:
                try:
                    l["used_mb"] = max(0, int(used_mb))
                except (TypeError, ValueError):
                    pass
            if loaded and l["state"] == "loading":
                l.update(state="held", loaded_at=now, load_confirmed=True)
                if self._gate and self._gate.get("lease_id") == lid:
                    self._set_gate(None)
                confirmed = True
            pub = dict(self._public(l))
        if confirmed:
            self._store(l)
            self._emit("gpu.lease_loaded", f"{l['client']} loaded on GPU {l['gpu']} "
                       f"({l.get('used_mb') if l.get('used_mb') is not None else '?'} of {l['mb']} MB leased) "
                       f"in {now - l['granted_at']:.0f}s", lease=lid, client=l["client"], gpu=l["gpu"],
                       mb=l["mb"], used_mb=l.get("used_mb"))
        return pub

    def release(self, lid, reason="released"):
        now = self.clock()
        with self._cv:
            l = self._leases.pop(lid, None)
            if not l:
                return False
            if self._gate and self._gate.get("lease_id") == lid:
                self._set_gate(None)
            self.counters["released"] += 1
            self._cv.notify_all()
        l.update(state="ended", ended_at=now, end_reason=reason)
        self._store(l, reason)
        self._emit("gpu.lease_released", f"{l['client']} released {l['mb']} MB on GPU {l['gpu']} ({reason}) "
                   f"after {now - (l['granted_at'] or l['requested_at']):.0f}s", lease=lid, client=l["client"],
                   gpu=l["gpu"], mb=l["mb"], reason=reason)
        return True

    # ------------------------------------------------------------------ making room
    @staticmethod
    def _safe(fn, default):
        try:
            return fn()
        except Exception:
            return default

    def _est_on_card(self, name, vram_bytes):
        """What unloading `name` frees on ONE card, MiB: a split model frees its share on
        each card; a single-card model may live on either card (Ollama's runner does not
        say which), so it counts in full -- the fresh sample afterwards is the truth."""
        need = self._safe(lambda: self._need_for(name), None) or {}
        if need.get("total_mib"):
            return need["total_mib"] / max(1, int(need.get("cards") or 1))
        return (vram_bytes or 0) / 2 ** 20

    def _make_room(self, card, deficit_mib, exclude, why, failed=None):
        """Unload idle Ollama models until about `deficit_mib` is freed on `card`; holds
        the load gate meanwhile so no load starts into the space being cleared. Returns
        the names unloaded (after waiting for a fresh nvidia-smi sample)."""
        with self._cv:
            if self._gate is not None:
                return []
            self._set_gate({"kind": "evict", "who": why, "gpu": card, "since": self.clock()})
        freed = []
        try:
            busy = self._safe(self._busy_models, set())
            warm = self._safe(self._kept_warm, set())
            cands = []
            for m in self._safe(self._loaded, []) or []:
                name = m.get("name")
                if not name or name in busy or name in exclude:
                    continue
                est = self._est_on_card(name, m.get("vram"))
                cands.append((name in warm, -est, name, est))
            cands.sort()
            got = 0.0
            for _warm, _neg, name, est in cands:
                if got >= deficit_mib:
                    break
                if name in self._safe(self._busy_models, set()):
                    continue                     # a request picked it up meanwhile
                ok = self._safe(lambda: self._unload(name), False)
                self.counters["evicted"] += 1 if ok else 0
                self._emit("gpu.lease_evicted" if ok else "gpu.lease_evict_failed",
                           (f"unloaded idle {name} (~{est:.0f} MB on GPU {card}) for {why}" if ok else
                            f"could not unload idle {name} for {why}"),
                           "info" if ok else "warning", model=name, gpu=card, est_mb=round(est))
                if ok:
                    freed.append(name)
                    got += est
                elif failed is not None:
                    failed.add(name)
            if freed:
                self._wait_fresh_sample(self.clock())
        finally:
            with self._cv:
                if self._gate and self._gate["kind"] == "evict":
                    self._set_gate(None)
        return freed

    def _wait_fresh_sample(self, after):
        """Until every card has a sample taken after `after` (the stream prints every 5 s)."""
        deadline = self.clock() + self.fresh_sample_wait_s
        while self.clock() < deadline:
            cards = self._cards()
            if cards and all((g.get("sample_t") or 0) > after for g in cards.values()):
                return True
            with self._cv:
                self._cv.wait(0.25)
        return False

    # ------------------------------------------------------------------ Ollama loads
    def _fits_ollama(self, need, cards, budgets):
        """(fits, {card: MiB short}) for an Ollama load of `need` against the budgets.
        A split model needs its share on every card; a single-card model must fit the
        card Ollama will pick, the one with the most free memory as the driver reports it."""
        if not cards:
            return False, {}
        total = float(need.get("total_mib") or 0)
        n = int(need.get("cards") or 1)
        if n >= 2 and len(cards) >= 2:
            per = total / n
            short = {i: per - b for i, b in budgets.items() if b < per}
            return not short, short
        pick = max(cards, key=lambda i: (cards[i]["total"] - cards[i]["used"], -i))
        b = budgets[pick]
        return (b >= total), ({} if b >= total else {pick: total - b})

    def ollama_load(self, model, wait_s=0, aborted=None, need=None):
        """Take the load gate for an Ollama load of `model`. With no lease anywhere this is
        just the gate (loads never overlap an external one). With leases, the load must
        fit the budget; idle Ollama models are unloaded and the leases on the short card
        asked to yield while it waits. Returns a LoadTicket; raises GpuBusy."""
        deadline = self.clock() + max(0.0, float(wait_s or 0))
        failed = set()
        asked = set()
        held_logged = False
        with self._cv:
            self._waiting_ollama += 1
        try:
            while True:
                self.tick()
                why = aborted() if aborted else None
                if why:
                    raise GpuBusy(str(why), "aborted")
                short = {}
                with self._cv:
                    gate, leases = self._gate, bool(self._leases)
                    if gate is None and not leases:
                        t = LoadTicket(self, model, "ollama")
                        self._set_gate({"kind": "ollama", "model": model, "who": "ollama", "since": self.clock(),
                                        "ticket": t})
                        return t
                if gate is None and leases:
                    if need is None:
                        need = self._safe(lambda: self._need_for(model), None) or {"total_mib": 0, "cards": 1,
                                                                                   "unknown": True}
                    cards = self._cards()
                    with self._cv:
                        budgets = self._budgets(cards)
                        ok, short = self._fits_ollama(need, cards, budgets)
                        if ok and self._gate is None:
                            t = LoadTicket(self, model, "ollama")
                            self._set_gate({"kind": "ollama", "model": model, "who": "ollama",
                                            "since": self.clock(), "ticket": t})
                            return t
                    if not ok and not held_logged:
                        held_logged = True
                        self.counters["ollama_held"] += 1
                        self._emit("gpu.ollama_load_held",
                                   f"load of {model} (~{need.get('total_mib', 0):.0f} MB) held: "
                                   + ", ".join(f"GPU {i} short {v:.0f} MB" for i, v in short.items())
                                   + " with GPU leases active", "warning", model=model, short=short)
                    if not ok and short:
                        freed = []
                        for card, deficit in short.items():
                            freed += self._make_room(card, deficit, exclude=failed | {model},
                                                     why=f"Ollama load of {model}", failed=failed)
                        if freed:
                            continue
                    if not ok:
                        with self._cv:
                            for l in self._leases.values():
                                if l["gpu"] in short and l["state"] == "held" and not l["revoke_requested"]:
                                    l["revoke_requested"] = True
                                    l["revoke_reason"] = f"Ollama needs GPU {l['gpu']} for {model}"
                                    asked.add(l["id"])
                                    self.counters["revoke_requests"] += 1
                                    self._emit("gpu.lease_revoke_requested",
                                               f"asked {l['client']} to release GPU {l['gpu']} when idle: "
                                               f"{l['revoke_reason']}", lease=l["id"], client=l["client"])
                if self.clock() >= deadline:
                    self.counters["ollama_refused"] += 1
                    holders = self.status()["leases"]
                    who = ", ".join(f"{l['client']} {l['mb']} MB on GPU {l['gpu']}" for l in holders) or "none"
                    if gate is not None:
                        msg = (f"GPU load gate busy ({gate['kind']}: {gate.get('model') or gate.get('who')}) "
                               f"for {wait_s:.0f}s")
                    else:
                        msg = (f"{model} does not fit beside the GPU leases ("
                               + ", ".join(f"GPU {i} short {v:.0f} MB" for i, v in short.items())
                               + f"); leases: {who}")
                    self._emit("gpu.ollama_load_refused", f"{model}: {msg}", "warning", model=model)
                    raise GpuBusy(msg, "gpu_leased", {"short": short, "leases": holders})
                with self._cv:
                    self._cv.wait(max(0.05, min(1.0, deadline - self.clock())))
        finally:
            with self._cv:
                self._waiting_ollama -= 1
                # whatever the outcome, this load no longer needs anyone to yield
                for lid in asked:
                    if lid in self._leases:
                        self._leases[lid]["revoke_requested"] = False
                        self._leases[lid]["revoke_reason"] = None

    def ollama_started(self):
        """Ollama's journal says a runner finished loading: the Ollama load holding the gate is
        done even if its request is still reading the prompt."""
        with self._cv:
            if self._gate and self._gate["kind"] == "ollama":
                t = self._gate.get("ticket")
                if t:
                    t.released = True
                self._set_gate(None)
                return True
        return False

    def _release_ticket(self, ticket):
        with self._cv:
            if self._gate and self._gate.get("ticket") is ticket:
                self._set_gate(None)
