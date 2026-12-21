"""Airlocks, checkpoints and the mission-start zone, from the bridge's zone telemetry (plan B6, 2026-12-19).

The mod (mod/.../conductor.lua, block "B6 zones", setting tele_zones) writes, per level:
  param zones      gate volumes found in the level (-1 = zone telemetry off / not read yet)
  param airlock    0 not in a gate, 1 I am in one, 2 every living player is, 3 a door there has shut (sealed)
  param safe_zone  1 while I am in the mission-start zone (until I first leave it)
  game  zone_scan / zone_def / airlock (in, all, sealed, open, out) / door / safe / location   the detail
The three params are the truth here and in the live director (GameState.params), so training and the game read the same thing.
Recordings made before the mod had this give has = False and no intervals; the mission starts are known for every recording.
Nothing reads this unless CONDUCTOR_AIRLOCK=1 (read when used, never at import).

    python -m conductor.nn.airlock table                 build / refresh cache/nn/airlocks.json, print what the recordings hold
    python -m conductor.nn.airlock check <recording>     one recording's missions, gates and silence places (cache untouched)
"""
from __future__ import annotations

import json
import os
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FLAG = "CONDUCTOR_AIRLOCK"
NF = 4                                  # net inputs per tick: in a gate, in the start zone, since the last gate, telemetry present
SINCE_S = 60.0
HAS_MIN = 0.9                           # a mission "has" zone telemetry when this share of it is covered
VERSION = 1
CACHE = os.path.join(HERE, "cache", "nn", "airlocks.json")


def on() -> bool:
    return os.environ.get(FLAG, "0") == "1"


def zones(ev) -> dict:
    """One recording's events (moments._events: [(t, GameEvent)], by time) -> intervals in game time:
    {"has": [[a, b]], "gate": [[a, b, level, id, kind, how]], "sealed": [[a, b]], "start": [[a, b]],
     "loc": [[t, name]], "scan": [[t, gates, airlocks, safe, triggers]]}. Old recordings: every list empty."""
    out = {"has": [], "gate": [], "sealed": [], "start": [], "loc": [], "scan": []}
    op = {"has": None, "gate": None, "sealed": None, "start": None}
    last_in, t = None, 0.0

    def close(k, t1):
        if op[k] is not None:
            a = op[k]
            op[k] = None
            if t1 > a[0]:
                out[k].append([a[0], t1] + a[1:])

    def edge(k, state, t0, extra=()):
        if state and op[k] is None:
            op[k] = [t0] + list(extra)
        elif not state:
            close(k, t0)

    for t, e in ev:
        d = e.data
        if e.kind == "hello":                                  # the bridge restarted: nothing carries over
            for k in op:
                close(k, t)
            last_in = None
        elif e.kind == "param":
            n, v = d.get("name"), d.get("value")
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            if n == "zones":
                edge("has", v >= 0, t)
            elif n == "airlock":
                if v >= 1 and op["gate"] is None:
                    i = last_in if last_in is not None and t - last_in[0] <= 1.0 else (t, None, None, None)
                    op["gate"] = [t, int(v), i[1], i[2], i[3]]
                elif v >= 1:
                    op["gate"][1] = max(op["gate"][1], int(v))
                else:
                    close("gate", t)
                edge("sealed", v >= 3, t)
            elif n == "safe_zone":
                edge("start", v >= 1, t)
        elif e.kind == "game":
            g = d.get("event")
            if g == "airlock" and d.get("what") == "in":
                last_in = (t, d.get("id"), d.get("kind"), d.get("how"))
            elif g == "location":
                out["loc"].append([t, str(d.get("name", ""))])
            elif g == "zone_scan":
                out["scan"].append([t] + [int(d.get(k) or 0) for k in ("gates", "airlocks", "safe", "triggers")])
    for k in op:
        close(k, t)
    return out


def _hub(ev, spans) -> list:
    """Which mission stretches are the ship (moments.hub_spans's rule, without its cache file)."""
    zt = [(t, e.data.get("value")) for t, e in ev if e.kind == "state" and e.data.get("group") == "music_zone"]

    def zone_at(t):
        z = None
        for tt, v in zt:
            if tt > t + 1.0:
                break
            z = v
        return z
    return [zone_at(a) == "hub" for a, _ in spans]


def _cover(iv, a, b) -> float:
    return sum(max(0.0, min(b, y) - max(a, x)) for x, y, *_ in iv)


def recording(path: str) -> dict:
    """zones() of one recording file + its missions (index = moments._missions(ev, end=False), as the marks number them)."""
    from conductor import moments as M
    ev = M._events(path)
    spans = M._missions(ev, end=False)
    z = zones(ev)
    hub = _hub(ev, spans)
    z["missions"] = [{"mission": k, "t0": float(a), "t1": float(b), "hub": bool(hub[k]),
                      "has": bool(b > a and _cover(z["has"], a, b) / (b - a) >= HAS_MIN)} for k, (a, b) in enumerate(spans)]
    return z


def table(names=None, folder=None, cache=CACHE) -> dict:
    """{recording file name: recording()} for recordings/darktide_*.jsonl (or `names`), cached by size + mtime.
    cache=None: nothing is read from or written to disk but the recordings themselves."""
    import glob
    folder = folder or os.path.join(HERE, "recordings")
    files = sorted(glob.glob(os.path.join(folder, "darktide_*.jsonl")))
    if names is not None:
        files = [f for f in files if os.path.basename(f) in names]
    c = {}
    if cache:
        try:
            c = json.load(open(cache, encoding="utf-8"))
        except (OSError, ValueError):
            c = {}
    if c.get("version") != VERSION:
        c = {"version": VERSION}
    out, dirty = {}, False
    for f in files:
        n, stamp = os.path.basename(f), [os.path.getsize(f), os.path.getmtime(f)]
        r = c.get(n)
        if r is None or r.get("stamp") != stamp:
            r = c[n] = dict(recording(f), stamp=stamp)
            dirty = True
        out[n] = r
    if dirty and cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        with open(cache + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(c, fh)
        os.replace(cache + ".tmp", cache)
    return out


def of_mission(tab: dict, rec: str, k: int) -> dict:
    """Mission k of a recording: {"t0", "t1", "hub", "has", "gates": [{"t0", "t1", "level", "id", "kind", "how"}],
    "sealed": [[a, b]], "start": [a, b] or None, "checkpoints": [{"t", "name"}]}; None if there is no such mission."""
    z = tab.get(rec)
    if z is None or not 0 <= k < len(z["missions"]):
        return None
    m = z["missions"][k]
    a, b = m["t0"], m["t1"]
    clip = lambda iv: [[max(a, x[0]), min(b, x[1])] + list(x[2:]) for x in iv if x[1] > a and x[0] < b]
    st = clip(z["start"])
    return dict(m, gates=[dict(zip(("t0", "t1", "level", "id", "kind", "how"), g)) for g in clip(z["gate"])],
                sealed=clip(z["sealed"]), start=st[0] if st else None,
                checkpoints=[{"t": t, "name": nm} for t, nm in z["loc"] if a <= t < b])


def places(tab: dict, rec: str, k: int, start_s: float = 60.0, pad: float = 10.0) -> list:
    """Where silence may sit in mission k (plan B1b, decision 2): [[a, b, why]] by time, game clock.
    "mission start": the first start_s seconds (every recording); "airlock" / "gate": each gate visit, pad s either side
    (only where the recording has zone telemetry). The ship gives []."""
    m = of_mission(tab, rec, k)
    if m is None or m["hub"]:
        return []
    out = [[m["t0"], min(m["t1"], m["t0"] + start_s), "mission start"]]
    for g in m["gates"]:
        out.append([max(m["t0"], g["t0"] - pad), min(m["t1"], g["t1"] + pad), g["kind"] or "gate"])
    return sorted(out, key=lambda x: x[0])


def clip(t0: float, t1: float, pl: list) -> list:
    """The parts of a stretch [t0, t1] that lie in places(): [[a, b, why]]; [] = none of it belongs there."""
    return [[max(t0, a), min(t1, b), why] for a, b, why in pl if min(t1, b) > max(t0, a)]


def inside(z, t, key: str = "gate") -> np.ndarray:
    """For times t (game clock, any shape): inside one of the recording's intervals (key: gate, sealed, start, has)?"""
    t = np.asarray(t, np.float64)
    out = np.zeros(t.shape, bool)
    for x in (z or {}).get(key, []):
        out |= (t >= x[0]) & (t < x[1])
    return out


def feats(tg: float, z, T: int = 96, tick: float = 0.4, dec: float = 10.0) -> np.ndarray:
    """(T, NF) per tick of a strip whose decision (game time tg) sits at dec: in a gate, in the start zone, time since the
    last gate / SINCE_S (1 = none yet), zone telemetry present. Past only; all 0 without telemetry (z None or no has)."""
    out = np.zeros((T, NF), np.float32)
    if not z or not z.get("has"):
        return out
    t = tg - dec + np.arange(T) * tick
    past = np.arange(T) <= int(round(dec / tick))
    inside = lambda iv: np.any([(t >= x[0]) & (t < x[1]) for x in iv], 0) if iv else np.zeros(T, bool)
    has = inside(z["has"]) & past
    ing = inside(z["gate"])
    ends = np.array(sorted(x[1] for x in z["gate"]), np.float64)
    i = np.searchsorted(ends, t, side="right") - 1
    since = np.where(i >= 0, np.clip((t - ends[np.clip(i, 0, None)]) / SINCE_S, 0.0, 1.0), 1.0) if len(ends) else np.ones(T)
    out[:, 0] = ing & has
    out[:, 1] = inside(z["start"]) & has
    out[:, 2] = np.where(ing, 0.0, since) * has
    out[:, 3] = has
    return out


def feats_batch(recs, tg, tab: dict, T: int = 96, tick: float = 0.4, dec: float = 10.0, device: str = "cuda", chunk: int = 8192):
    """feats() for many moments at once on the GPU: recs [N] recording names, tg [N] game times -> (N, T, NF) float16."""
    import torch
    out = torch.zeros(len(recs), T, NF, dtype=torch.float16, device=device)
    if len(recs) == 0:
        return out
    names = sorted({r for r in recs})
    rid = {r: i for i, r in enumerate(names)}

    def pad(key, col):
        rows = [[x[col] for x in (tab.get(r) or {}).get(key, [])] for r in names]
        K = max(1, max(len(r) for r in rows))
        return torch.tensor([r + [float("nan")] * (K - len(r)) for r in rows], dtype=torch.float64, device=device)
    H0, H1, G0, G1, S0, S1 = pad("has", 0), pad("has", 1), pad("gate", 0), pad("gate", 1), pad("start", 0), pad("start", 1)
    E = torch.nan_to_num(G1, nan=float("inf")).sort(1).values                # gate ends, by time; padding last
    ri = torch.tensor([rid[r] for r in recs], device=device)
    tgt = torch.as_tensor(np.asarray(tg, np.float64), device=device)
    off = torch.arange(T, device=device, dtype=torch.float64) * tick - dec
    past = torch.arange(T, device=device) <= int(round(dec / tick))
    ins = lambda a, b, t: ((t[:, None, :] >= a[:, :, None]) & (t[:, None, :] < b[:, :, None])).any(1)   # NaN padding: False
    for k in range(0, len(recs), chunk):
        r = ri[k:k + chunk]
        t = tgt[k:k + chunk, None] + off[None]
        has = ins(H0[r], H1[r], t) & past[None]
        ing = ins(G0[r], G1[r], t)
        e = E[r]
        i = torch.searchsorted(e, t.contiguous(), right=True) - 1
        last = e.gather(1, i.clamp_min(0))
        since = torch.where(i >= 0, ((t - last) / SINCE_S).clamp(0.0, 1.0), torch.ones_like(t))
        o = out[k:k + chunk]
        o[..., 0] = (ing & has).half()
        o[..., 1] = (ins(S0[r], S1[r], t) & has).half()
        o[..., 2] = (torch.where(ing, torch.zeros_like(since), since) * has).half()
        o[..., 3] = has.half()
    return out


class Live:
    """The same inputs as the live game shows them: GameState.params (airlock, safe_zone, zones), seen every director tick."""
    KEEP_S = 90.0                        # >= SINCE_S + the strip's past: older exits read as "long ago" either way

    def __init__(self):
        self.reset()

    def reset(self):
        self.h = deque()                 # (now, in gate, in start zone, has) at every change
        self.exits = deque()             # when gates were left

    def see(self, params, now: float):
        def num(k, d):
            v = params.get(k)
            return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else d
        s = (num("airlock", 0.0) >= 1.0, num("safe_zone", 0.0) >= 1.0, num("zones", -1.0) >= 0.0)
        if self.h and self.h[-1][1:] == s:
            return
        if self.h and self.h[-1][1] and not s[0]:
            self.exits.append(now)
        self.h.append((now,) + s)
        while len(self.h) > 1 and self.h[1][0] < now - self.KEEP_S:
            self.h.popleft()
        while self.exits and self.exits[0] < now - self.KEEP_S:
            self.exits.popleft()

    def strip(self, now: float, T: int, tick: float, dec: float) -> np.ndarray:
        out = np.zeros((T, NF), np.float32)
        if not self.h:
            return out
        t = now - dec + np.arange(T) * tick
        past = np.arange(T) <= int(round(dec / tick))
        ts = np.array([x[0] for x in self.h])
        i = np.searchsorted(ts, t, side="right") - 1
        st = np.array([x[1:] for x in self.h], bool)[np.clip(i, 0, None)] & (i >= 0)[:, None]
        has = st[:, 2] & past
        ends = np.array(self.exits, np.float64)
        j = np.searchsorted(ends, t, side="right") - 1
        since = np.where(j >= 0, np.clip((t - ends[np.clip(j, 0, None)]) / SINCE_S, 0.0, 1.0), 1.0) if len(ends) else np.ones(T)
        out[:, 0] = st[:, 0] & has
        out[:, 1] = st[:, 1] & has
        out[:, 2] = np.where(st[:, 0], 0.0, since) * has
        out[:, 3] = has
        return out


def coverage(tab: dict) -> dict:
    ms = [m for z in tab.values() for m in z["missions"] if not m["hub"]]
    return {"recordings": len(tab), "missions (not the ship)": len(ms), "missions with zone telemetry": int(sum(m["has"] for m in ms)),
            "gate visits": int(sum(len(z["gate"]) for z in tab.values())), "start zones": int(sum(len(z["start"]) for z in tab.values())),
            "checkpoints (area names)": int(sum(len(z["loc"]) for z in tab.values()))}


def main(argv=None):
    import sys
    a = list(sys.argv[1:] if argv is None else argv)
    if a[:1] == ["table"]:                       # build / refresh cache/nn/airlocks.json, print coverage
        print(json.dumps(coverage(table()), indent=1))
    elif a[:1] == ["check"] and len(a) >= 2:     # one recording, cache untouched
        p = a[1] if a[1].endswith(".jsonl") else a[1] + ".jsonl"
        n = os.path.basename(p)                  # a name in recordings/, or the path of a recording anywhere
        tab = table(names={n}, folder=os.path.dirname(os.path.abspath(p)) if os.path.isfile(p) else None, cache=None)
        if n not in tab:
            print(f"no such recording: {n}")
            return 1
        z = tab[n]
        print(json.dumps({"scan": z["scan"], "has": z["has"], "checkpoints": len(z["loc"])}))
        for m in z["missions"]:
            print(json.dumps(of_mission(tab, n, m["mission"])))
            print(json.dumps(places(tab, n, m["mission"])))
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
