"""The Conductor net's foresight: what the game does in the next seconds, learned from every recorded mission.

2026-12-13 user: "there's a lot of telemetry to use for prediction training ... we need to min-max the amount of data".
Needs no ratings and no audio: the recording itself says what came next. Older recordings have no enemy distances; those
inputs are marked missing, and the same inputs are hidden at random in the detailed ones, so both teach the same net.

It is a part of the Conductor net (its weights travel in the same file), not a model of its own. One causal reading of the
telemetry, a row every 0.4 s; the live app and training build the rows with the same code (Feed).

  python -m conductor.nn.foresee build     recordings -> cache/nn/foresee_rows.pt
  python -m conductor.nn.foresee train     held-out test per session group vs the hand rule, then the final weights
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
from collections import deque

import numpy as np

from .seam import HERE

ROWS = os.path.join(HERE, "cache", "nn", "foresee_rows.pt")
OUT = os.environ.get("FORESEE_OUT") or os.path.join(HERE, "models", "foresee.pt")                    # read by training, then carried inside the Conductor net
TICK = 0.4
WIN = 160                                                           # 64 s of game read at a time
BURN = 25                                                           # rows before the first forecast that counts

# name: (default, scale, cap)
BASE = {"player_health": (100, 100, 1.5), "player_attack_intensity": (0, 1, 3), "minion_counter_global": (0, 60, 3),
        "player_locked_in_melee": (0, 1, 2)}
MID = {"tension": (0, 100, 2), "kills_5s": (0, 10, 3), "toughness": (100, 100, 2), "horde_near": (0, 1, 2),
       "boss_near": (0, 1, 2), "aggro_near": (0, 20, 3)}
FOE = {"foe_10": (0, 15, 3), "foe_20": (0, 30, 2), "foe_40": (0, 40, 2), "foe_70": (0, 60, 2), "foe_nearest": (99, 40, 2),
       "foe_coming": (0, 30, 2), "foe_closing": (0, 30, 2), "foe_speed": (0, 6, 2), "foe_known": (0, 60, 2), "foe_new5": (0, 20, 2),
       "foe_groups": (0, 6, 2), "eta_1": (99, 20, 1.5), "eta_5": (99, 20, 1.5), "eta_10": (99, 20, 1.5), "eta_20": (99, 20, 1.5),
       "eta_bulk": (99, 20, 1.5), "mon_dist": (99, 50, 2), "mon_eta": (99, 20, 1.5), "speed": (0, 6, 2),
       "nearest_ally": (0, 40, 2), "team_down": (0, 2, 2), "team_standing": (4, 4, 1)}
GRAB = ("pounced", "netted", "mutant_charged", "knocked_down", "grabbed", "consumed", "warp_grabbed", "hogtied", "dead")
NEAR = ("special", "elite", "monster", "chaos_hound", "renegade_netgunner", "cultist_mutant", "chaos_poxwalker_bomber", "sniper")
LEVEL = {"none": 0.0, "low": 0.33, "medium": 0.66, "high": 1.0}
STATE = 15
# 2026-12-14 user: anticipation from the telemetry itself, nothing game-specific ("we're not going to have this level of
# telemetry all the time, especially in other games"). The pacing over minutes, from the enemy count alone: any game
# that says how many enemies are close can give these. (The GRU only reads 64 s; hordes come minutes apart.)
EXTRA = ("crowd mean 30s", "crowd max 30s", "crowd mean 2m", "crowd max 2m", "since crowd", "since quiet", "arrivals 5m",
         "usual gap", "into the gap", "kills per min", "specials 2m", "since special")
NX = len(EXTRA)
NF = len(BASE) + len(MID) + len(FOE) + 2 * len(NEAR) + STATE + NX + 2
NF_OLD = NF - NX                                                    # nets before 2026-12-14 (pass 14): no pacing block
I_MID, I_FOE, I_NEAR = len(BASE), len(BASE) + len(MID), len(BASE) + len(MID) + len(FOE)
I_STATE = I_NEAR + 2 * len(NEAR)
I_EXTRA = I_STATE + STATE


def legacy(row: np.ndarray) -> np.ndarray:
    """A row as a pre-2026-12-14 foresight reads it (no pacing block)."""
    return np.concatenate([row[..., :I_EXTRA], row[..., -2:]], -1)

# what it foresees: yes/no within a window, then amounts
YES = ("horde 5s", "horde 10s", "boss 10s", "crowd 4s", "crowd 8s", "clears 5s", "special 5s", "special 10s", "caught 5s", "caught 10s",
       "arrival 5s", "arrival 10s")                              # a NEW crowd: nobody much around for 4 s before it
HOW = ("crowd +2s", "crowd +5s", "crowd +10s", "attacked +3s", "attacked +8s", "kills +5s", "enemies +10s")
# 2026-12-26 user: it should learn "when the most likely time is that we're going to clash with the enemies". CONDUCTOR_FORE_CLASH=1
# (build / train only): two more chances, behind the others, so a net with the old foresight reads as before (its own width).
SOON = ("clash 5s", "clash 10s") if os.environ.get("CONDUCTOR_FORE_CLASH", "0") == "1" else ()
OLD_OUT = len(YES) + len(HOW)
NOUT = OLD_OUT + len(SOON)
CROWD = 7                                                           # reflex.Moments.here: this many within 20 m = it is here


class Feed:
    """Game events in, one row of numbers out."""

    def __init__(self):
        self.p, self.s = {}, {}
        self.near = deque()
        self.t0 = None
        self.horde_end = self.boss_end = self.caught = None
        self.pace = deque()                                         # (t, foe_20, kills_5s) every row, 2 minutes
        self.arr = deque(maxlen=8)                                   # crowd arrivals (7+ within 20 m after 4 s without)
        self.last_here = self.last_quiet = self.last_spec = None
        self.specs = deque()

    def _pacing(self, now: float) -> np.ndarray:
        v = np.zeros(NX, np.float32)
        if not self.has_foe:
            return v
        f20, k5 = self.p.get("foe_20", 0.0), self.p.get("kills_5s", 0.0)
        pc = self.pace
        pc.append((now, f20, k5))
        while pc and pc[0][0] < now - 120.0:
            pc.popleft()
        here = f20 >= CROWD
        if here and (self.last_here is None or now - self.last_here > 4.0):
            self.arr.append(now)
        if here:
            self.last_here = now
        if f20 <= 2:
            self.last_quiet = now
        for t, kind, breed, dist in self.near:
            if kind == "special" and (not self.specs or t > self.specs[-1]):
                self.specs.append(t)
                self.last_spec = t
        while self.specs and self.specs[0] < now - 120.0:
            self.specs.popleft()
        a30 = [x[1] for x in pc if x[0] >= now - 30.0]
        a120 = [x[1] for x in pc]
        cap = lambda x, c: min(c, max(0.0, x))
        since = lambda t, sc: 1.0 if t is None else cap((now - t) / sc, 1.0)
        arr5 = [t for t in self.arr if t >= now - 300.0]
        gaps = np.diff(list(self.arr)) if len(self.arr) >= 2 else np.zeros(0)
        gap = float(np.median(gaps)) if len(gaps) else 0.0
        v[:] = (cap(np.mean(a30) / 15, 2), cap(max(a30) / 30, 2), cap(np.mean(a120) / 15, 2), cap(max(a120) / 30, 2),
                since(self.last_here, 300.0), since(self.last_quiet, 120.0), cap(len(arr5) / 5, 2),
                cap(gap / 180, 1.5), cap((now - self.arr[-1]) / gap, 2) if gap > 0 and self.arr else 0.0,
                cap(np.mean([x[2] for x in pc if x[0] >= now - 60.0]) * 12 / 60, 2), cap(len(self.specs) / 5, 2),
                since(self.last_spec, 180.0))
        return v

    def add(self, t: float, kind: str, d: dict):
        if kind == "param":
            try:
                self.p[d.get("name")] = float(d.get("value"))
            except (TypeError, ValueError):
                pass
        elif kind == "state":
            g, v = d.get("group"), str(d.get("value")).lower()
            if g == "music_game_state" and v == "mission" and self.s.get(g) != "mission":
                self.t0, self.horde_end, self.boss_end, self.caught = t, None, None, None
                self.near.clear()
                self.pace.clear(); self.arr.clear(); self.specs.clear()
                self.last_here = self.last_quiet = self.last_spec = None
            self.s[g] = v
        elif kind == "game" and d.get("event") == "enemy_near":
            self.near.append((t, str(d.get("kind")), str(d.get("breed")), float(d.get("dist") or 99)))

    @property
    def has_foe(self) -> bool:
        return "foe_20" in self.p

    def flags(self) -> dict:
        c = self.s.get("music_combat", "none")
        return {"horde": c.startswith("horde"), "boss": c == "boss", "caught": self.s.get("player_state") in GRAB,
                "hub": self.s.get("music_zone") == "hub" or self.s.get("music_game_state") not in (None, "mission"),
                "foe": self.has_foe, "mid": "tension" in self.p}

    def row(self, now: float) -> np.ndarray:
        out = np.zeros(NF, np.float32)
        j = 0
        for group, have in ((BASE, True), (MID, "tension" in self.p), (FOE, self.has_foe)):
            for n, (dv, sc, cap) in group.items():
                if have:
                    out[j] = min(cap, max(0.0, self.p.get(n, dv)) / sc)
                j += 1
        while self.near and self.near[0][0] < now - 6.0:
            self.near.popleft()
        if self.has_foe:
            for k, n in enumerate(NEAR):
                ds = [x[3] for x in self.near if x[1] == n or n in x[2]]
                out[j + 2 * k] = min(2.0, len(ds) / 3.0)
                out[j + 2 * k + 1] = 1.0 - min(1.0, min(ds) / 60.0) if ds else 0.0
        j += 2 * len(NEAR)
        s, f = self.s.get, self.flags()
        if f["horde"]:
            self.horde_end = now
        if f["boss"]:
            self.boss_end = now
        if f["caught"]:
            self.caught = now
        since = lambda t: 1.0 if t is None else min(1.0, (now - t) / 240.0)
        c = s("music_combat", "none")
        ps = s("player_state", "none")
        out[j:j + STATE] = (c == "normal", c == "horde_low", c == "horde_high", c == "boss",
                            LEVEL.get(s("minion_aggro_intensity", "none"), 0.0), LEVEL.get(s("suppression_state", "none"), 0.0),
                            s("music_objective", "none") != "none", LEVEL.get(s("event_intensity", "none"), 0.0),
                            s("event_category", "none") == "end_event", f["caught"], ps in ("last_wound", "catapulted"),
                            since(self.horde_end), since(self.boss_end), since(self.caught),
                            min(1.5, (now - (self.t0 if self.t0 is not None else now)) / 1500.0))
        out[I_EXTRA:I_EXTRA + NX] = self._pacing(now)
        out[-2], out[-1] = f["mid"], f["foe"]
        return out


def net(d: int = 96, drop: float = 0.3, nf: int = None, nout: int = None):
    nf, nout = nf or NF, nout or NOUT
    import torch
    import torch.nn as nn

    class Foresight(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(2 * nf, d), nn.GELU(), nn.Dropout(drop))
            self.rnn = nn.GRU(d, d, 2, batch_first=True, dropout=drop)
            self.out = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, nout))

        def forward(self, x):
            """(b, rows, NF) -> (b, rows, NOUT) raw: yes/no logits, then amounts. A row only sees itself and earlier ones."""
            k = 5
            old = torch.cat([x[:, :1].expand(-1, min(k, x.shape[1]), -1), x[:, :-k]], 1)[:, :x.shape[1]]   # 2 s earlier: the trend
            h = self.inp(torch.cat([x, x - old], -1))
            return self.out(torch.cat([self.rnn(h)[0], h], -1))

        @staticmethod
        def view(o):
            """As the rest of the net reads it: chances 0..1 and amounts."""
            z = [torch.sigmoid(o[..., :len(YES)]), o[..., len(YES):OLD_OUT].clamp(0, 2)]
            return torch.cat(z + [torch.sigmoid(o[..., OLD_OUT:])] * (o.shape[-1] > OLD_OUT), -1)
    return Foresight()


# ── recordings -> rows and what came next ─────────────────────────────────────────────────────────────────
def _read(path):
    ev = []
    for line in open(path, encoding="utf-8", errors="replace"):
        try:
            e = json.loads(line)
        except Exception:
            continue
        if isinstance(e.get("t"), (int, float)) and e.get("k") in ("param", "state", "game"):
            ev.append((float(e["t"]), e["k"], e))
    ev.sort(key=lambda x: x[0])
    return ev


def build() -> list:
    """[{name, t, x (rows, NF), y (rows, NOUT), ok (rows, NOUT), foe20, eta10, eta20, coming}], one per unique recording."""
    import torch
    from ..events import DEFAULT_EVENT_PATH                             # the last session, when it isn't filed yet
    files, sig, recs = glob.glob(os.path.join(HERE, "recordings", "darktide_*.jsonl")), [], []
    files = sorted(files + [DEFAULT_EVENT_PATH] * os.path.exists(DEFAULT_EVENT_PATH), key=os.path.getsize, reverse=True)
    for f in files:
        ev = _read(f)
        s = {(t, d.get("value")) for t, k, d in ev if k == "param" and d.get("name") in ("player_attack_intensity", "minion_counter_global")}
        if len(s) < 200 or any(len(s & o) > 0.3 * min(len(s), len(o)) for o in sig):      # empty, or a copy / part of another
            continue
        sig.append(s)
        fd, k, rows, fl, raw, ts = Feed(), 0, [], [], [], []
        now = ev[0][0]
        while now <= ev[-1][0]:
            while k < len(ev) and ev[k][0] <= now:
                fd.add(*ev[k])
                k += 1
            rows.append(fd.row(now))
            q = fd.flags()
            fl.append([q["horde"], q["boss"], q["caught"], q["hub"], q["mid"], q["foe"]])
            g = fd.p.get
            raw.append([g("foe_20", 0), g("eta_10", 99), g("eta_20", 99), g("foe_coming", 0),
                        sum(1 for x in fd.near if x[1] == "special" and x[0] > now - TICK and x[3] <= 30),
                        g("player_attack_intensity", 0), g("kills_5s", 0), g("minion_counter_global", 0)])
            ts.append(now)
            now += TICK
        x, fl, raw = np.stack(rows), np.array(fl, bool), np.array(raw, np.float32)
        y, ok = _targets(fl, raw, together(ts, [e for e in ev if e[1] == "param"]) if SOON else None)
        recs.append({"name": os.path.basename(f), "t": np.array(ts), "x": torch.from_numpy(x), "y": torch.from_numpy(y),
                     "ok": torch.from_numpy(ok), "raw": raw, "live": ~fl[:, 3]})
        print(f"{os.path.basename(f)}: {(~fl[:, 3]).sum() * TICK / 60:.0f} min in missions, "
              f"{'detailed' if fl[:, 5].any() else 'older'}", flush=True)
    torch.save(recs, ROWS)
    return recs


def together(ts, ev) -> np.ndarray:
    """Is the player together with enemies at each row (nn/clash.py: a kill with 3+ within 10 m, or 5+ there for a while)"""
    from . import clash as CL
    ts, v = np.asarray(ts, np.float64), {"foe_10": [(-1e9, 0.0)], "kills_5s": [(-1e9, 0.0)]}
    for t, _, d in ev:
        if d.get("name") in v:
            v[d["name"]].append((t, float(d.get("value") or 0)))
    fine = np.arange(ts[0], ts[-1] + TICK, CL.STEP)
    s = [x[np.searchsorted(x[:, 0], fine, side="right") - 1, 1] for x in map(np.array, v.values())]
    met = CL.meets(fine, *s)
    return np.stack([CL.since(ts, met) < TICK, np.isin(np.arange(len(ts)), np.searchsorted(ts, CL.clashes(met)))], 1)


def _targets(fl, raw, met=None):
    n = len(fl)
    s = lambda sec: int(round(sec / TICK))

    def soon(a, sec, gap=1):                                         # true somewhere in the next sec seconds
        c = np.concatenate([[0], np.cumsum(a.astype(np.int64))])
        i = np.arange(n)
        lo, hi = np.minimum(i + gap, n), np.minimum(i + s(sec) + 1, n)
        return (c[hi] - c[lo]) > 0
    at = lambda a, sec: a[np.minimum(np.arange(n) + s(sec), n - 1)]
    horde, boss, caught, hub, mid, foe = fl.T
    f20, spec, att, kills, total = raw[:, 0], raw[:, 4] > 0, raw[:, 5], raw[:, 6], raw[:, 7]
    here = f20 >= CROWD
    come = np.zeros(n, bool)
    come[_arrivals(f20, ~hub)] = True
    y = np.stack([soon(horde, 5), soon(horde, 10), soon(boss, 10), soon(here, 4), soon(here, 8), soon(f20 <= 2, 5), soon(spec, 5),
                  soon(spec, 10), soon(caught, 5), soon(caught, 10),
                  soon(come, 5, 2), soon(come, 10, 2),
                  np.minimum(at(f20, 2) / 30, 2), np.minimum(at(f20, 5) / 30, 2), np.minimum(at(f20, 10) / 30, 2),
                  np.minimum(at(att, 3), 2), np.minimum(at(att, 8), 2), np.minimum(at(kills, 5) / 10, 2),
                  np.minimum(at(total, 10) / 60, 2)], 1).astype(np.float32)
    t = ~hub & ~at(hub, 10) & (np.arange(n) < n - s(10))
    ok = np.stack([t & ~horde, t & ~horde, t & ~boss, t & foe & ~here, t & foe & ~here, t & foe & here, t & foe, t & foe, t & ~caught,
                   t & ~caught, t & foe & (f20 < CROWD), t & foe & (f20 < CROWD), t & foe, t & foe, t & foe, t, t, t & mid, t], 1)
    if SOON:                                                         # the next clash; asked while no fight is on
        q, c = met.T if met is not None else np.zeros((2, n), bool)
        busy = np.array([q[max(0, i - s(4)):i + 1].any() for i in range(n)])
        y = np.concatenate([y, np.stack([soon(c, 5), soon(c, 10)], 1).astype(np.float32)], 1)
        ok = np.concatenate([ok, np.repeat((t & foe & ~busy & (met is not None))[:, None], 2, 1)], 1)
    return y, ok


# ── learning ──────────────────────────────────────────────────────────────────────────────────────────────
def _pack(recs):
    """Everything on the card as one long strip, with the window starts that stay inside a recording."""
    import torch
    x, y, ok = (torch.cat([r[k] for r in recs]).cuda() for k in ("x", "y", "ok"))
    st, o = [], 0
    for r in recs:
        live = np.concatenate([[0], np.cumsum(r["live"])])
        n = len(r["x"])
        s0 = np.arange(0, max(0, n - WIN))
        st.append(o + s0[(live[s0 + WIN] - live[s0]) > WIN // 2])
        o += n
    return x, y, ok.float(), torch.tensor(np.concatenate(st), device="cuda")


def _loss(o, y, ok, w):
    import torch
    F = torch.nn.functional
    k = len(YES)
    a = F.binary_cross_entropy_with_logits(o[..., :k], y[..., :k], reduction="none")
    b = F.smooth_l1_loss(o[..., k:], y[..., k:], reduction="none", beta=0.1) * 4
    if o.shape[-1] > OLD_OUT:
        b = torch.cat([b[..., :OLD_OUT - k], F.binary_cross_entropy_with_logits(o[..., OLD_OUT:], y[..., OLD_OUT:], reduction="none")], -1)
    l = torch.cat([a, b], -1) * ok
    return ((l.sum((0, 1)) / ok.sum((0, 1)).clamp_min(1.0)) * w).sum() / w.sum()


def _fit(tr, va, steps=2400, bs=256, seed=0, log=""):
    import torch
    torch.manual_seed(seed)
    X, Y, K, st = _pack(tr)
    V = _pack(va) if va else None
    m = net(d=int(os.environ.get("FORESEE_D", 96)), drop=float(os.environ.get("FORESEE_DROP", 0.3))).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=float(os.environ.get("FORESEE_WD", 0.05)))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.1)
    w = torch.ones(NOUT, device="cuda")
    w[[YES.index("arrival 5s"), YES.index("arrival 10s")]] = 3.0
    w[OLD_OUT:] = 3.0
    w[[len(YES) + HOW.index("attacked +3s"), len(YES) + HOW.index("attacked +8s")]] = 0.2     # mostly noise
    ar = torch.arange(WIN, device="cuda")
    vs = V[3][torch.linspace(0, len(V[3]) - 1, 1500).long().cuda()] if V else None
    best, keep, bad = 1e9, None, 0
    for i in range(steps):
        ix = st[torch.randint(len(st), (bs,), device="cuda")][:, None] + ar
        x = X[ix].clone()
        hide = torch.rand(bs, device="cuda") < 0.3                   # read this one as if it were an older recording
        x[hide, :, I_FOE:I_STATE] = 0
        x[hide, :, I_EXTRA:I_EXTRA + NX] = 0
        if os.environ.get("FORESEE_NO_PACING") == "1":                # the 2026-12-14 comparison: same data, no pacing
            x[:, :, I_EXTRA:I_EXTRA + NX] = 0
        x[hide, :, -1] = 0
        both = hide & (torch.rand(bs, device="cuda") < 0.2)
        x[both, :, I_MID:I_FOE] = 0
        x[both, :, -2] = 0
        sc = torch.exp(torch.randn(bs, 1, 1, device="cuda") * 0.1)   # slightly bigger / smaller crowds
        x[..., I_FOE:I_FOE + 4] *= sc
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(x)
        loss = _loss(o[:, BURN:].float(), Y[ix][:, BURN:], K[ix][:, BURN:], w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sch.step()
        if V and (i % 100 == 99 or i == steps - 1):
            m.eval()
            with torch.no_grad():
                jx = vs[:, None] + ar
                vl = float(_loss(m(V[0][jx])[:, BURN:].float(), V[1][jx][:, BURN:], V[2][jx][:, BURN:], w))
            m.train()
            if vl < best - 1e-4:
                best, keep, bad = vl, (i + 1, {k: v.detach().clone() for k, v in m.state_dict().items()}), 0
            else:
                bad += 1
                if bad >= 8:
                    break
    if keep:
        m.load_state_dict(keep[1])
        print(f"{log}best at step {keep[0]}, unseen loss {best:.4f}", flush=True)
    return m.eval(), (keep[0] if keep else steps)


def read(m, x):
    """Forecast for every row of one recording (windows overlap, so each row has at least a window's history, as live)."""
    import torch
    n = len(x)
    out = torch.zeros(n, m.out[-1].out_features)
    with torch.no_grad():
        hop = WIN // 2
        s0 = list(range(0, max(1, n - WIN + hop), hop))
        for k in range(0, len(s0), 256):
            part = s0[k:k + 256]
            b = torch.stack([torch.nn.functional.pad(x[s:s + WIN], (0, 0, 0, max(0, WIN - len(x[s:s + WIN])))) for s in part]).cuda()
            o = m.view(m(b)).float().cpu()
            for s, q in zip(part, o):
                a = 0 if s == 0 else hop
                e = min(WIN, n - s)
                if e > a:
                    out[s + a:s + e] = q[a:e]
    return out


def _auc(y, p):
    o = np.argsort(p, kind="stable")
    r = np.empty(len(p))
    r[o] = np.arange(1, len(p) + 1)
    n1 = y.sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / max(1, n1 * (len(y) - n1)))


def _fires(on, live, refr=14.0, hold=0.5):
    """Ticks where a warning would go off: held for half a second, then quiet for refr seconds."""
    out, since, last = [], None, -1e9
    for i, v in enumerate(on):
        if not v or not live[i]:
            since = None
            continue
        since = i if since is None else since
        if (i - since) * TICK >= hold - TICK and (i - last) * TICK >= refr:
            out.append(i)
            last = i
    return np.array(out, int)


def _arrivals(f20, live):
    """The crowd gets here (7+ within 20 m) after at least 4 s without one."""
    here = f20 >= CROWD
    q = int(4 / TICK)
    return np.array([i for i in range(q, len(here)) if here[i] and live[i] and not here[i - q:i].any()], int)


def warn_score(recs, ons):
    """(right, caught, warnings per 10 min): share of warnings followed by a crowd in 10 s; share of arrivals warned 0.8-10 s ahead."""
    good = fires = hit = arr = 0
    mins = 0.0
    for r, on in zip(recs, ons):
        f20, live = r["raw"][:, 0], r["live"]
        fi, ar = _fires(on & (f20 < CROWD), live), _arrivals(f20, live)
        good += sum(bool(((ar > i) & (ar <= i + 10 / TICK)).any()) for i in fi)
        fires += len(fi)
        hit += sum(bool(((fi < a - 1) & (fi >= a - 10 / TICK)).any()) for a in ar)
        arr += len(ar)
        mins += live.sum() * TICK / 60
    return good / max(1, fires), hit / max(1, arr), fires / mins * 10


def train(folds: int = 4):
    import torch
    from .gpu import job, release
    if not os.path.exists(ROWS):
        build()
    recs = torch.load(ROWS, weights_only=False)
    if recs[0]["y"].shape[1] != NOUT:                              # rows made with / without the clash
        recs = build()
    recs.sort(key=lambda r: -int(r["live"].sum()))
    with job("foresee", need_mb=2000):
        t0 = time.time()
        sets = [[i for i in range(len(recs)) if (i if (i // folds) % 2 == 0 else folds - 1 - i % folds) % folds == f] for f in range(folds)]
        oof, at = [None] * len(recs), []
        for f, te in enumerate(sets):
            m, n = _fit([r for i, r in enumerate(recs) if i not in te], [recs[i] for i in te], log=f"part {f + 1}/{folds}: ")
            at.append(n)
            for i in te:
                oof[i] = read(m, recs[i]["x"])
            release(m)
        res = {}
        Y, K, P = (np.concatenate([np.asarray(a) for a in q]) for q in ([r["y"] for r in recs], [r["ok"] for r in recs], oof))
        for j, n in enumerate(YES + HOW + SOON):
            k = K[:, j]
            y, p = Y[k, j], P[k, j]
            if j < len(YES) or j >= OLD_OUT:
                res[n] = {"auc": round(_auc(y > 0.5, p), 3), "share": round(float(y.mean()), 3)}
            else:
                res[n] = {"r2": round(1 - float(((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 3)}
            print(f"  {n:13s} {res[n]}", flush=True)
        det = [i for i, r in enumerate(recs) if bool((r["x"][:, -1] > 0).any())]
        D = [recs[i] for i in det]
        rule = warn_score(D, [(r["raw"][:, 0] <= 6) & (((r["raw"][:, 1] <= 6) & (r["raw"][:, 3] >= 20)) | (r["raw"][:, 2] <= 8)) for r in D])
        print("hand rule: right %.2f, arrivals warned %.2f, %.1f per 10 min" % rule, flush=True)
        c8, tab = YES.index("arrival 10s"), []
        for th in np.arange(0.1, 0.96, 0.05):
            s = warn_score(D, [np.asarray(oof[i][:, c8]) >= th for i in det])
            tab.append((round(float(th), 2),) + tuple(round(v, 3) for v in s))
            print("foresight at %.2f: right %.2f, arrivals warned %.2f, %.1f per 10 min" % ((th,) + s), flush=True)
        # live threshold: as often right as the hand rule (or better), then the most arrivals warned
        okay = [r for r in tab if r[1] >= rule[0] and r[2] > rule[1]]
        pick = max(okay, key=lambda r: r[2]) if okay else (None,)     # not better: the hand rule keeps the warnings
        print("live threshold", pick, flush=True)
        n = int(np.mean(at) * 1.1)
        from .scoreboard import HELD12                            # 2026-12-23: never the held-out missions, so foresee_check and the
        hold = set(json.load(open(os.path.join(HERE, "cache", "nn", "holdout.json"), encoding="utf-8"))["hold"])      # scoreboard stay fair
        keep = [r for r in recs if r["name"] not in hold and not any(r["name"].startswith(h[0]) for h in HELD12)]
        print(f"final: {len(keep)} of {len(recs)} recordings (the others are held out)", flush=True)
        m, _ = _fit(keep, None, steps=max(300, n), seed=1)
        torch.save({"state": {k: v.cpu() for k, v in m.state_dict().items()}, "nf": NF, "nout": NOUT, "test": res, "rule": rule, "table": tab, "at": pick[0],
                    "oof": {recs[i]["name"]: (recs[i]["t"], oof[i].half()) for i in range(len(recs))}}, OUT)
        print(f"saved, {time.time() - t0:.0f} s", flush=True)


def for_moments(ck, miss, moms, every_s: float, t_of=None) -> np.ndarray:
    """(moments, TMAX, NOUT): what it foresaw at every tick up to each decision - from a copy that never saw that session.
    Made-up variants of a moment get the same forecast, warped in time as selftrain.augment warped their game.
    t_of(m) -> the time of a real moment (self-training rounds: decisions sit off the 2 s grid); None = by its label."""
    from ..strip import PRE_S, POST_S, STEP
    from .decisions import TMAX
    a, b, hop = int(PRE_S / STEP), int(POST_S / STEP), max(1, int(round(every_s / STEP)))
    when = {}
    for name, rows in miss:
        for i in range(a + 1, len(rows) - b - 1, hop):
            when[f"{name}@{rows[i]['t']:.0f}"] = rows[i]["t"]                 # the label is rounded to a second
    nout = int(ck.get("nout") or NOUT)
    out = np.zeros((len(moms), TMAX, nout), np.float16)
    dec = int(PRE_S / TICK)
    rng = np.random.default_rng(1)                                            # the same draws as augment(real, copies, seed=1)
    cur = None
    for k, m in enumerate(moms):
        if not m.get("aug"):
            cur = np.zeros((TMAX, nout), np.float16)
            name, t = m["src"].split("@")[0], (t_of(m) if t_of is not None else when.get(m["src"]))
            if name in ck["oof"] and t is not None:
                ts, f = ck["oof"][name]
                at = np.searchsorted(ts, t - PRE_S + np.arange(dec + 1) * TICK, side="right") - 1
                cur[:dec + 1] = np.where((at >= 0)[:, None], f.numpy()[np.maximum(at, 0)], 0)
            out[k] = cur
            continue
        r, sh = float(np.exp(rng.uniform(np.log(0.7), np.log(1.4)))), int(rng.integers(-3, 4))
        rng.uniform(0.5, 1.7), rng.uniform(0.5, 1.8), rng.uniform(0.6, 1.5)
        src = np.rint(np.clip(dec + (np.arange(TMAX) - dec) / r - sh, 0, dec)).astype(int)
        out[k, :dec + 1] = cur[src[:dec + 1]]
    return out


class Sight:
    """Live: hears every game event, keeps a forecast per 0.4 s. Runs on the processor (a few ms, ~2 times a second)."""

    def __init__(self, ck: dict):
        nf = int(ck["foresee"]["inp.0.weight"].shape[1]) // 2      # a net from before the pacing block reads the old row
        self.nout = int(ck["foresee"]["out.3.weight"].shape[0])   # (a net from before the clash forecast: fewer)
        self.m = net(d=int(ck["foresee"]["inp.0.weight"].shape[0]), nf=nf, nout=self.nout)
        self.m.load_state_dict(ck["foresee"])
        self.old = nf == NF_OLD
        self.m.eval()
        self.at = ck.get("fore_at")                                # None: the hand rule warns better, keep it
        self.feed, self.rows, self.out, self.last = Feed(), deque(maxlen=WIN), deque(maxlen=WIN), -1e9
        self.now, self.mem, self.n = None, [None, None], 0

    def _clear(self):
        self.rows.clear()
        self.out.clear()
        self.now, self.mem, self.n = None, [None, None], 0

    @classmethod
    def of(cls, path: str):
        """The foresight inside a Conductor net file (None: that net has none)."""
        import torch
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            return cls(ck) if ck.get("foresee") else None
        except Exception as e:
            print("foresight not loaded:", repr(e), flush=True)
            return None

    def event(self, kind, d, now):
        if kind == "state" and d.get("group") == "music_game_state" and d.get("value") == "mission" and \
                self.feed.s.get("music_game_state") != "mission":
            self._clear()
        self.feed.add(now, kind, d)

    def tick(self, now):
        if now - self.last < TICK - 0.02:
            return
        import torch
        self.last = now if now - self.last > 1.0 else self.last + TICK
        r_ = self.feed.row(now)
        self.rows.append(legacy(r_) if getattr(self, "old", False) else r_)
        # one new row at a time. Two memories, each started afresh every 64 s, half of that apart; the older one speaks:
        # 32-64 s of history, as in training (read), for the price of two rows instead of 160
        x = torch.from_numpy(self.rows[-1])
        old = torch.from_numpy(self.rows[max(0, len(self.rows) - 6)])
        th = torch.get_num_threads()
        torch.set_num_threads(1)                                      # tiny sums: sharing them out over busy cores is 4x slower
        with torch.no_grad():
            h = self.m.inp(torch.cat([x, x - old])[None, None])
            best = None
            for k in (0, 1):
                age = (self.n + k * WIN // 2) % WIN
                if age == 0:
                    self.mem[k] = None
                z, self.mem[k] = self.m.rnn(h, self.mem[k])
                if best is None or age > best[0]:
                    best = (age, z)
            o = self.m.view(self.m.out(torch.cat([best[1], h], -1)))[0, 0].numpy()
        torch.set_num_threads(th)
        self.n += 1
        self.out.append((now, o))
        self.now = o

    def chance(self, what: str) -> float:
        return float(self.now[YES.index(what)]) if self.now is not None and len(self.rows) >= BURN else 0.0

    def strip(self, now, dec: int, n: int) -> np.ndarray:
        """(n, NOUT) as training saw it: the decision at tick dec, the forecasts before it, zeros after."""
        x = np.zeros((n, self.nout), np.float32)
        if self.out:
            ts = np.array([t for t, _ in self.out])
            at = np.searchsorted(ts, now + (np.arange(dec + 1) - dec) * TICK + 1e-3, side="right") - 1
            for i, j in enumerate(at):
                if j >= 0:
                    x[i] = self.out[j][1]
        return x


if __name__ == "__main__":
    {"build": build, "train": train}[sys.argv[1]]()
