"""The marker: a training-only teacher that learns where the user's mission marks go (2026-12-17).

User: "do you get the rough idea and you can rough in the other missions?" ... "Once the model's been trained and
reviewed, then you can get it to do the rough markup on the stuff that I haven't done, and it shouldn't process the stuff
that I've done."

Input: a mission's raw game telemetry on a 2-per-second grid (every numeric parameter the mod sends, held at its last
value, + enemy / ability / voice / sound events). It may look ahead (it marks recordings afterwards, it never runs in the
game). Output per grid step: how likely a mark of each kind belongs there (hit, drop, build, calm, song) and whether the
step is inside a "no music" / "leave the song playing" stretch.

  python -m conductor.nn.marker check     train on one marked mission, find the marks of the other (and the reverse);
                                          train on the first 70 % of each, find the last 30 %. cache/nn/marker/check.json
  python -m conductor.nn.marker train     one model on every mark -> models/marker.pt (after `check` was reviewed)
  python -m conductor.nn.marker rough     marks for the missions with none of the user's -> review/marks_rough/
                                          (never a mission the user has marked)

Never shipped: a teacher like the judge. Its marks are a rough-in for the user to correct, at a lower weight than theirs.
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(HERE, "cache", "nn", "marker")
MODEL = os.path.join(HERE, "models", "marker.pt")
ROUGH = os.path.join(HERE, "review", "marks_rough")
HZ = 2.0
POINTS = ("hit", "drop", "build", "calm", "song")
SPANS = ("nothing", "keep")
SIGMA = {"hit": 1.0, "drop": 1.5, "build": 1.5, "calm": 1.5, "song": 2.0}     # s: a mark is "about here"
TOL = {"hit": 2.0, "drop": 4.0, "build": 4.0, "calm": 4.0, "song": 4.0}       # s: found = a guess this close
PARAMS = ("foe_10", "foe_20", "foe_40", "foe_70", "foe_known", "foe_new5", "foe_groups", "foe_offlevel", "foe_nearest",
          "foe_speed", "foe_coming", "foe_closing", "foe_reads", "eta_1", "eta_5", "eta_10", "eta_20", "eta_bulk",
          "tension", "kills_5s", "player_attack_intensity", "minion_counter_global", "aggro_near", "toughness",
          "player_health", "player_locked_in_melee", "team_down", "team_standing", "mon_dist", "mon_eta", "horde_near",
          "boss_near", "nearest_ally", "speed")
EVENTS = ("special", "elite", "monster", "special close", "elite close", "monster close", "ability", "kill special",
          "kill elite", "kill monster", "kill other", "vo", "sound", "state high", "state low")
CLOSE_M = 15.0
NF = 2 * len(PARAMS) + len(EVENTS)


# ── data ────────────────────────────────────────────────────────────────────────────────────────────────────
def features(path: str, a: float, b: float):
    """(frames, NF) float32 for the mission [a, b] of a recording, and the grid's times."""
    from .. import moments as M
    n = int(math.ceil((b - a) * HZ)) + 1
    val = np.full((n, len(PARAMS)), np.nan, np.float32)
    ev = np.zeros((n, len(EVENTS)), np.float32)
    pi, ei = {k: i for i, k in enumerate(PARAMS)}, {k: i for i, k in enumerate(EVENTS)}
    for t, e in M._events(path):
        if t > b:
            break
        d = e.data
        if e.kind == "param":
            k, v = d.get("name"), d.get("value")
            if k in pi and isinstance(v, (int, float, bool)):
                if t >= a:
                    val[int((t - a) * HZ), pi[k]] = float(v)
            continue
        if t < a:
            continue
        f, name = int((t - a) * HZ), None
        if e.kind == "game":
            g = d.get("event")
            if g == "enemy_near" and d.get("kind") in ("special", "elite", "monster"):
                ev[f, ei[d["kind"]]] += 1
                if float(d.get("dist") or 1e9) <= CLOSE_M:
                    ev[f, ei[d["kind"] + " close"]] += 1
            elif g == "ability":
                name = "ability"
            elif g in ("kill", "enemy_down") and not d.get("standin"):
                name = "kill " + (d.get("kind") if d.get("kind") in ("special", "elite", "monster") else "other")
        elif e.kind in ("vo", "sound"):
            name = e.kind
        elif e.kind == "state" and d.get("group") == "event_intensity":
            name = "state high" if str(d.get("value")) not in ("low", "none", "None") else "state low"
        if name:
            ev[f, ei[name]] += 1
    seen = np.zeros_like(val)
    cur = np.full(len(PARAMS), np.nan, np.float32)
    for i in range(n):                                           # held at the last value sent
        m = ~np.isnan(val[i])
        cur[m] = val[i][m]
        val[i] = cur
        seen[i] = ~np.isnan(cur)
    val = np.nan_to_num(val, nan=0.0)
    val = np.sign(val) * np.log1p(np.abs(val))                   # counts and metres: what matters is the ratio
    return np.concatenate([val, seen, np.minimum(ev, 4.0)], 1).astype(np.float32), a + np.arange(n) / HZ


def targets(marks: list, times: np.ndarray):
    """(frames, points + spans) in 0..1."""
    y = np.zeros((len(times), len(POINTS) + len(SPANS)), np.float32)
    for m in marks:
        k = m.get("kind")
        if k in POINTS:
            g = np.exp(-0.5 * ((times - float(m["t"])) / SIGMA[k]) ** 2)
            y[:, POINTS.index(k)] = np.maximum(y[:, POINTS.index(k)], g)
        elif k in SPANS and m.get("t_end") is not None:
            y[(times >= float(m["t"])) & (times <= float(m["t_end"])), len(POINTS) + SPANS.index(k)] = 1.0
    return y


def marked() -> list:
    """[{name, path, a, b (the mission), t0, t1 (the marked stretch), split, marks, X, times, Y}] of the user's marked missions."""
    from .. import moments as M
    from . import mark_reward as MR
    out = []
    for rec, marks in sorted(MR.by_recording().items()):
        marks = [m for m in marks if m.get("kind") in POINTS + SPANS]
        path = os.path.join(HERE, "recordings", rec)
        if len(marks) < 8 or not os.path.exists(path):
            continue
        ev = M._events(path)
        for mi, t0, t1, split in MR.stretches(marks):
            spans = M._missions(ev)
            a, b = max(spans, key=lambda s: min(s[1], t1) - max(s[0], t0))
            ms = [m for m in marks if m["mission"] == mi]
            X, times = features(path, a, b)
            out.append({"name": f"{rec[:-6]} m{mi}", "rec": rec[:-6], "mission": mi, "path": path, "a": a, "b": b,
                        "t0": t0, "t1": t1, "split": split, "marks": ms, "X": X, "times": times, "Y": targets(ms, times)})
    return out


def unmarked() -> list:
    """[(recording, mission index, path, a, b)] with none of the user's marks (a copy of a marked recording counts as marked)."""
    from .. import moments as M
    done_sizes, done = set(), set()
    for m in marked():
        done.add((m["rec"], m["mission"]))
        done_sizes.add((os.path.getsize(m["path"]), m["mission"]))
    out, seen = [], set()
    for p in sorted(glob.glob(os.path.join(HERE, "recordings", "darktide_*.jsonl"))):
        sz, rec = os.path.getsize(p), os.path.basename(p)[:-6]
        if sz in seen:
            continue
        seen.add(sz)
        try:
            spans = M._missions(M._events(p))
        except Exception:
            continue
        for i, (a, b) in enumerate(spans):
            if (rec, i) in done or (sz, i) in done_sizes or b - a < 240:
                continue
            out.append((rec, i, p, a, b))
    return out


# ── model ───────────────────────────────────────────────────────────────────────────────────────────────────
def net(d: int = 64, drop: float = 0.3):
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, dil):
            super().__init__()
            self.c = nn.Conv1d(d, d, 5, padding=2 * dil, dilation=dil)
            self.n, self.a, self.o = nn.GroupNorm(8, d), nn.GELU(), nn.Dropout(drop)

        def forward(self, x):
            return x + self.o(self.a(self.n(self.c(x))))

    class Marker(nn.Module):
        def __init__(self):
            super().__init__()
            self.i = nn.Conv1d(NF, d, 1)
            self.b = nn.Sequential(*[Block(k) for k in (1, 2, 4, 8, 16, 32)])     # sees about a minute each way
            self.h = nn.Conv1d(d, len(POINTS) + len(SPANS), 1)

        def forward(self, x):                                     # (B, T, NF) -> (B, T, outputs) logits
            return self.h(self.b(self.i(x.transpose(1, 2)))).transpose(1, 2)
    return Marker()


def _norm(sets):
    """Mean / spread of the telemetry values over the training frames (events are left as counts)."""
    X = np.concatenate([x for x, _, _ in sets])
    mu, sd = X.mean(0), X.std(0) + 1e-3
    mu[len(PARAMS):], sd[len(PARAMS):] = 0.0, 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


def fit(sets, seed: int = 0, steps: int = 800, crop: int = 360, batch: int = 64):
    """sets: [(X, Y, mask of the frames that may teach)]. Everything on the GPU; crops are drawn there."""
    import torch
    import torch.nn.functional as F
    dev = torch.device("cuda")
    torch.manual_seed(seed)
    mu, sd = _norm(sets)
    g = torch.Generator(device=dev).manual_seed(seed)
    data = []
    for X, Y, W in sets:
        if len(X) < crop + 2 or not W.any():
            continue
        data.append((torch.tensor((X - mu) / sd, device=dev), torch.tensor(Y, device=dev), torch.tensor(W.astype(np.float32), device=dev)))
    model = net().to(dev)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    share = torch.tensor([float(len(d[0])) for d in data], device=dev)
    ar = torch.arange(crop, device=dev)
    pos_w = torch.tensor([6.0] * len(POINTS) + [2.0] * len(SPANS), device=dev)
    model.train()
    for _ in range(steps):
        which = torch.multinomial(share, batch, replacement=True, generator=g)
        xs, ys, ws = [], [], []
        for j, (X, Y, W) in enumerate(data):
            nb = int((which == j).sum())
            if not nb:
                continue
            st = torch.randint(0, len(X) - crop, (nb,), device=dev, generator=g)
            ix = st[:, None] + ar[None]
            xs.append(X[ix]); ys.append(Y[ix]); ws.append(W[ix])
        x, y, w = torch.cat(xs), torch.cat(ys), torch.cat(ws)
        x = x + 0.1 * torch.randn(x.shape, device=dev, generator=g)                          # the model is tiny next to
        x = x * (torch.rand((x.shape[0], 1, x.shape[2]), device=dev, generator=g) > 0.1)     # the data: noise, inputs dropped
        loss = (F.binary_cross_entropy_with_logits(model(x), y, pos_weight=pos_w, reduction="none") * w[:, :, None]).sum() / (w.sum() * y.shape[2] + 1e-6)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return model, mu, sd


def predict(model, mu, sd, X):
    import torch
    with torch.no_grad():
        x = torch.tensor((X - mu) / sd, device="cuda")[None]
        return torch.sigmoid(model(x))[0].float().cpu().numpy()


# ── check ───────────────────────────────────────────────────────────────────────────────────────────────────
def peaks(p: np.ndarray, n: int, gap_s: float = 6.0) -> list:
    """Frames of the n highest values no closer than gap_s to each other."""
    p, out, gap = p.copy(), [], int(gap_s * HZ)
    for _ in range(n):
        i = int(np.argmax(p))
        if p[i] <= -1:
            break
        out.append(i)
        p[max(0, i - gap):i + gap + 1] = -2
    return out


def found(times, p, marks, kind, lo, hi, rng=None):
    """(marks of this kind in [lo, hi] with one of the model's guesses within TOL, how many marks, the same by chance)."""
    ts = [float(m["t"]) for m in marks if m["kind"] == kind and lo <= float(m["t"]) <= hi]
    if not ts:
        return None
    sel = (times >= lo) & (times <= hi)
    tt, pp = times[sel], p[sel]
    hit = lambda guess: sum(1 for t in ts if len(guess) and np.min(np.abs(guess - t)) <= TOL[kind])
    got = hit(tt[peaks(pp, len(ts))])
    rng = rng or np.random.default_rng(0)
    chance = float(np.mean([hit(tt[peaks(rng.random(len(pp)), len(ts))]) for _ in range(300)]))
    return got, len(ts), chance


def _score(tag, model, mu, sd, m, lo, hi, rows, seed):
    p = predict(model, mu, sd, m["X"])
    for k, kind in enumerate(POINTS):
        r = found(m["times"], p[:, k], m["marks"], kind, lo, hi, np.random.default_rng(seed))
        if r:
            rows.append({"test": tag, "on": m["name"], "kind": kind, "seed": seed, "found": r[0], "of": r[1], "chance": round(r[2], 2)})
    sel = (m["times"] >= lo) & (m["times"] <= hi)
    for j, kind in enumerate(SPANS):
        y = m["Y"][sel, len(POINTS) + j] > 0.5
        if y.any() and not y.all():
            q = p[sel, len(POINTS) + j]
            order = np.argsort(q)
            rank = np.empty(len(q)); rank[order] = np.arange(len(q))
            auc = (rank[y].mean() - (y.sum() - 1) / 2) / (len(q) - y.sum())
            rows.append({"test": tag, "on": m["name"], "kind": kind, "seed": seed, "auc": round(float(auc), 3), "seconds": float(y.sum() / HZ)})


def check(seeds: int = 5) -> dict:
    from .gpu import release
    ms = marked()
    if not ms:
        raise SystemExit("no marked missions")
    inside = lambda m, lo, hi: (m["times"] >= lo) & (m["times"] <= hi)
    rows = []
    for seed in range(seeds):
        if len(ms) >= 2:                                         # a mission it never saw: train on the others
            for i, m in enumerate(ms):
                tr = [(o["X"], o["Y"], inside(o, o["t0"], o["t1"])) for j, o in enumerate(ms) if j != i]
                model, mu, sd = fit(tr, seed)
                _score("other mission", model, mu, sd, m, m["t0"], m["t1"], rows, seed)
                release(model)
        tr = [(m["X"], m["Y"], inside(m, m["t0"], m["split"])) for m in ms]      # the later part of the same missions
        model, mu, sd = fit(tr, seed)
        for m in ms:
            _score("later part", model, mu, sd, m, m["split"], m["t1"], rows, seed)
        release(model)
    table = {}
    for r in rows:
        if "found" in r:
            t = table.setdefault((r["test"], r["kind"]), [0, 0, 0.0])
            t[0] += r["found"]; t[1] += r["of"]; t[2] += r["chance"]
    summ = [{"test": k[0], "kind": k[1], "found": round(v[0] / max(1, v[1]), 3), "chance": round(v[2] / max(1, v[1]), 3),
             "marks": v[1] // seeds} for k, v in sorted(table.items())]
    for test in sorted({k[0] for k in table}):
        v = [x for k, x in table.items() if k[0] == test]
        summ.append({"test": test, "kind": "all", "found": round(sum(x[0] for x in v) / max(1, sum(x[1] for x in v)), 3),
                     "chance": round(sum(x[2] for x in v) / max(1, sum(x[1] for x in v)), 3), "marks": sum(x[1] for x in v) // seeds})
    out = {"missions": [{"name": m["name"], "marks": len(m["marks"]), "minutes": round((m["t1"] - m["t0"]) / 60, 1)} for m in ms],
           "seeds": seeds, "tolerance_s": TOL, "summary": summ, "rows": rows}
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "check.json"), "w", encoding="utf-8"), indent=1)
    return out


def train(seed: int = 0) -> str:
    import torch
    ms = marked()
    model, mu, sd = fit([(m["X"], m["Y"], (m["times"] >= m["t0"]) & (m["times"] <= m["t1"])) for m in ms], seed, steps=1200)
    torch.save({"state": model.state_dict(), "mu": mu, "sd": sd, "params": PARAMS, "events": EVENTS, "points": POINTS, "spans": SPANS,
                "missions": [m["name"] for m in ms], "marks": sum(len(m["marks"]) for m in ms)}, MODEL)
    return MODEL


ROUGH_TRAIN = os.path.join(HERE, "cache", "nn", "marker", "rough_train")   # guesses for training only (not shown on the marking page)
EXTRA_KINDS = ("calm", "drop")                # C6: guessed only with CONDUCTOR_FB_ROUGH_CALM_DROP=1, written to ROUGH_TRAIN
ROUGH_KINDS = ("build", "hit", "nothing")   # 2026-12-18: only the kinds the check showed carry to new missions


def _keep_dismissed(rec: str, mi: int, marks: list) -> list:
    """2026-12-18: a re-made set of guesses gets new ids. A guess the user deleted (rough_dismissed, by old id) stays
    deleted: a new one of the same kind within 2 s of it (or overlapping a deleted stretch) is left out."""
    old_p = os.path.join(ROUGH, f"{rec}_m{mi}.json")
    mine = os.path.join(HERE, "review", "marks", f"{rec}_m{mi}.json")
    try:
        gone = set(json.load(open(mine, encoding="utf-8")).get("rough_dismissed") or [])
        old = json.load(open(old_p, encoding="utf-8")).get("marks") or []
    except (OSError, ValueError):
        return marks
    dead = [m for m in old if m.get("id") in gone]
    if not dead:
        return marks
    def near(m, x):
        if m["kind"] != x["kind"]:
            return False
        a0, a1 = m["t"], m.get("t_end", m["t"])
        b0, b1 = x["t"], x.get("t_end", x["t"])
        return a0 - 2.0 <= b1 and b0 - 2.0 <= a1
    return [m for m in marks if not any(near(m, x) for x in dead)]


def rough(min_p: float = 0.5, kinds: tuple | None = None) -> list:
    """Marks for every mission the user has not marked, as files the marking page can show beside theirs."""
    import torch
    extra = os.environ.get("CONDUCTOR_FB_ROUGH_CALM_DROP", "0") == "1"
    kinds = tuple(kinds if kinds is not None else ROUGH_KINDS) + (EXTRA_KINDS if extra else ())
    ck = torch.load(MODEL, map_location="cuda", weights_only=False)
    model = net().to("cuda")
    model.load_state_dict(ck["state"])
    model.eval()
    os.makedirs(ROUGH, exist_ok=True)
    if extra:
        os.makedirs(ROUGH_TRAIN, exist_ok=True)
    done = []
    for rec, mi, path, a, b in unmarked():
        X, times = features(path, a, b)
        p = predict(model, ck["mu"], ck["sd"], X)
        marks = []
        for k, kind in enumerate(POINTS):
            if kind not in kinds:
                continue
            for i in peaks(p[:, k], len(times)):
                if p[i, k] < min_p:
                    break
                marks.append({"id": f"r{kind[0]}{i}", "kind": kind, "t": round(float(times[i]), 2), "p": round(float(p[i, k]), 3), "rough": True})
        for j, kind in enumerate(SPANS):
            if kind not in kinds:
                continue
            on = p[:, len(POINTS) + j] >= min_p
            i = 0
            while i < len(on):
                if on[i]:
                    e = i
                    while e + 1 < len(on) and on[e + 1]:
                        e += 1
                    if (e - i) / HZ >= 6.0:
                        marks.append({"id": f"r{kind[0]}{i}", "kind": kind, "t": round(float(times[i]), 2), "t_end": round(float(times[e]), 2),
                                      "p": round(float(p[i:e + 1, len(POINTS) + j].mean()), 3), "rough": True})
                    i = e + 1
                else:
                    i += 1
        marks.sort(key=lambda m: m["t"])
        if extra:                                   # calm / drop-in guesses go to the training-only folder
            xm = [x for x in marks if x["kind"] in EXTRA_KINDS]
            marks = [x for x in marks if x["kind"] not in EXTRA_KINDS]
            json.dump({"recording": rec, "mission": mi, "rough": True, "marks": xm},
                      open(os.path.join(ROUGH_TRAIN, f"{rec}_m{mi}.json"), "w", encoding="utf-8"), indent=1)
        marks = _keep_dismissed(rec, mi, marks)
        json.dump({"recording": rec, "mission": mi, "rough": True, "marks": marks},
                  open(os.path.join(ROUGH, f"{rec}_m{mi}.json"), "w", encoding="utf-8"), indent=1)
        done.append((rec, mi, len(marks)))
    return done


def main(a: list) -> None:
    from .gpu import job
    cmd = a[0] if a else "check"
    with job("marker " + cmd, need_mb=1500):
        if cmd == "check":
            out = check(int(a[1]) if len(a) > 1 else 5)
            for m in out["missions"]:
                print(f"marked: {m['name']}  {m['marks']} marks over {m['minutes']} min")
            print(f"{'test':15s} {'kind':6s} {'found':>6s} {'chance':>7s} {'marks':>6s}")
            for r in out["summary"]:
                print(f"{r['test']:15s} {r['kind']:6s} {r['found']:6.0%} {r['chance']:7.0%} {r['marks']:6d}")
            for r in out["rows"]:
                if "auc" in r and r["seed"] == 0:
                    print(f"{r['test']:15s} {r['kind']:8s} stretch found with AUC {r['auc']} ({r['seconds']:.0f} s) on {r['on']}")
        elif cmd == "train":
            print(train())
        elif cmd == "rough":
            for rec, mi, n in rough():
                print(f"{rec} m{mi}: {n} rough marks")
        else:
            raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main(sys.argv[1:])
