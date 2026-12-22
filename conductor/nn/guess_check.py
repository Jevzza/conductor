"""Plan C6: are the marker's guesses right? Leave-one-mission-out test, then a per-kind use / drop verdict and weight.

The marker (a training-only teacher) is trained on four marked missions and guesses the fifth; its guesses are decoded
as `marker.rough` does (peaks >= 6 s apart with p >= 0.5; stretches of 6 s or longer) for EVERY kind, and scored against
the user's marks of the held-out mission with the training rule (a user mark of the kind within +/- 1 bar), a time-shift
chance baseline, a local-jitter baseline and bootstrap intervals (conductor/nn/guess_measure.py).

Rule per kind (fixed in advance, design_judge_guesses.md + review):
  use  if  lower 95 % bound of precision > upper 95 % bound of the shift chance AND > the jitter chance
           AND precision > chance on at least 4 of the 5 held-out missions AND at least 30 guesses
  drop otherwise.   hit / song / keep are also marked "untestable" (too few or too unevenly marked).
  weight = (p - chance) / (1 - chance), capped at 0.5, using the LOWEST of: this run, the two missions marked before any
  guess was ever shown, and the earlier fair test (guess1219_result.json). Rewards only, never penalties.
Guessed no-music stays at mission start only, weight 0.3 (owner decision; it fails this rule's own test: 20 stretches,
2 user marks at a mission start).

    python -m conductor.nn.guess_check            the test (5 seeds x 5 missions x 1200 steps, ~6 min GPU)
    python -m conductor.nn.guess_check dry        plumbing only (random numbers, no GPU)
    -> cache/nn/judge2/guess_check.json  (dry: guess_check_dry.json)
"""
from __future__ import annotations

import hashlib
import glob
import json
import os
import sys
import time

import numpy as np

from .seam import HERE
from . import guess_measure as G

OUT_DIR = os.path.join(HERE, "cache", "nn", "judge2")
SEEDS, STEPS, MIN_P = 5, 1200, 0.5
CLEAN = (("darktide_2026-12-12_184526", 2), ("darktide_2026-12-15_202916", 0))   # marked before any guess was shown
UNTESTABLE = {"hit": "the user's hit marking varies fivefold between missions (0.36-1.89 per minute)",
              "song": "19 user marks in all", "keep": "3 user marks in all"}
CAP, MIN_GUESSES = 0.5, 30


def weight(p: float, chance: float) -> float:
    """Reward weight of a guess: (precision - chance) / (1 - chance), capped."""
    return float(max(0.0, min(CAP, (p - chance) / max(1e-9, 1.0 - chance))))


def jitter_chance(sets, tol, n: int = 600) -> float:
    """Precision when every guess is moved 6-20 s either way (wrapped inside its marked stretch)."""
    rng = np.random.default_rng(7)
    out = []
    for _ in range(n):
        gp = gn = 0.0
        for g, u, t0, t1 in sets:
            L = t1 - t0
            s = rng.uniform(6.0, 20.0, len(g)) * rng.choice([-1.0, 1.0], len(g))
            gg = t0 + np.mod(g + s - t0, L)
            gp += TOL.w(G.nearest(gg, u)).sum()
            gn += len(gg)
        out.append(gp / max(gn, 1e-9))
    return float(np.mean(out))


TOL = None


def signature() -> dict:
    h = hashlib.sha1()
    for p in sorted(glob.glob(os.path.join(HERE, "review", "marks", "*.json"))):
        if not p.endswith((".audition.json", ".verdicts.json")):   # (marks.py _SIDE: side files hold no marks)
            h.update(open(p, "rb").read())
    mk = os.path.join(HERE, "models", "marker.pt")
    return {"marks_sha1": h.hexdigest()[:16], "marker_mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(mk)))
            if os.path.exists(mk) else None}


def decide(kind: str, r: dict, earlier: dict | None) -> dict:
    ps = r["precision"]
    lo, chance, chance_hi = r["precision_95"][0] or 0.0, r["chance"], r["chance_95"][1]
    ok = (lo > chance_hi and lo > r["jitter_chance"] and r["missions_above_chance"] >= 4 and r["guesses"] >= MIN_GUESSES)
    figs = [ps] + ([r["clean_precision"]] if r.get("clean_precision") is not None else []) + (
        [earlier["precision"]] if earlier else [])
    ch = [chance] + ([r["clean_chance"]] if r.get("clean_chance") is not None else []) + ([earlier["chance"]] if earlier else [])
    ws = [weight(a, b) for a, b in zip(figs, ch)]
    out = {"verdict": "use" if ok else "drop", "weight": round(min(ws), 3) if ok else 0.0,
           "precision": ps, "precision_95": r["precision_95"], "chance": chance, "chance_95": r["chance_95"],
           "jitter_chance": r["jitter_chance"], "guesses": r["guesses"], "user_marks": r["user_marks"],
           "missions_above_chance": r["missions_above_chance"], "clean_two_missions": r.get("clean_precision"),
           "earlier_fair_test": earlier}
    if kind in UNTESTABLE and not ok:
        out["verdict"] = "drop"
        out["untestable"] = UNTESTABLE[kind]
    return out


def main(dry: bool = False) -> dict:
    global TOL
    from . import marker as MK
    from .gpu import release
    B = G.bars()
    TOL = G.Tol(bar=B)
    ms = MK.marked()
    inside = lambda m: (m["times"] >= m["t0"]) & (m["times"] <= m["t1"])
    rng = np.random.default_rng(0)
    clean_ix = [i for i, m in enumerate(ms) if (m["rec"], m["mission"]) in CLEAN]
    dec = {}
    for seed in range(1 if dry else SEEDS):
        for i, m in enumerate(ms):
            if dry:
                p = rng.random((len(m["times"]), len(MK.POINTS) + len(MK.SPANS))) ** 4
            else:
                model, mu, sd = MK.fit([(o["X"], o["Y"], inside(o)) for j, o in enumerate(ms) if j != i], seed, steps=STEPS)
                p = MK.predict(model, mu, sd, m["X"])
                release(model)
            dec[(seed, i)] = _decode(MK, p, m["times"], MIN_P)
        print(f"seed {seed + 1} done", flush=True)
    seeds = sorted({k[0] for k in dec})
    earlier = {}
    try:
        res0 = json.load(open(os.path.join(HERE, "cache", "nn", "guess1219_result.json"), encoding="utf-8"))
        pb = res0["test_a_v1_guesses_vs_later_user_marks"]["points"]["build"]["vs_all_user_marks"]["bar_mix"]
        earlier["build"] = {"precision": pb["precision"], "chance": pb["precision_chance"]}
    except Exception:
        pass
    rep = {"dry_run_random_numbers": dry, "when": time.strftime("%Y-%m-%d %H:%M"), "seeds": len(seeds), "steps": STEPS,
           "min_p": MIN_P, "missions": [m["name"] for m in ms], "clean_missions": [ms[i]["name"] for i in clean_ix],
           "signature": signature(), "kinds": {}}
    for kind in MK.POINTS:
        rows = []
        for seed in seeds:
            sets = [(np.array([t for t in dec[(seed, i)][kind] if m["t0"] <= t <= m["t1"]]),
                     np.array([float(x["t"]) for x in m["marks"] if x["kind"] == kind]), m["t0"], m["t1"])
                    for i, m in enumerate(ms)]
            st = G.shift_stats(sets, TOL, 600)
            st.update(G.boot(sets, TOL, 1000))
            above = 0
            for s_ in sets:
                if len(s_[0]) and len(s_[1]):
                    a = G.shift_stats([s_], TOL, 200)
                    above += int(a["precision"] > a["precision_chance"])
            row = {"guesses": sum(len(s_[0]) for s_ in sets), "user_marks": sum(len(s_[1]) for s_ in sets), "st": st,
                   "above": above, "jitter": jitter_chance(sets, TOL, 300)}
            if clean_ix:
                cs = [sets[i] for i in clean_ix]
                if sum(len(s_[0]) for s_ in cs):
                    c_ = G.shift_stats(cs, TOL, 300)
                    row["clean"] = (c_["precision"], c_["precision_chance"], sum(len(s_[0]) for s_ in cs))
            rows.append(row)
        mean = lambda f: float(np.mean([f(r) for r in rows]))
        cl = [r["clean"] for r in rows if "clean" in r]
        r = {"guesses": mean(lambda r: r["guesses"]), "user_marks": rows[0]["user_marks"],
             "precision": mean(lambda r: r["st"]["precision"]), "chance": mean(lambda r: r["st"]["precision_chance"]),
             "precision_95": [mean(lambda r: r["st"]["precision_95"][0] or 0.0), mean(lambda r: r["st"]["precision_95"][1] or 0.0)],
             "chance_95": [mean(lambda r: r["st"]["precision_chance_95"][0]), mean(lambda r: r["st"]["precision_chance_95"][1])],
             "jitter_chance": mean(lambda r: r["jitter"]), "missions_above_chance": int(round(mean(lambda r: r["above"]))),
             "clean_precision": float(np.mean([c[0] for c in cl])) if cl else None,
             "clean_chance": float(np.mean([c[1] for c in cl])) if cl else None,
             "clean_guesses": float(np.mean([c[2] for c in cl])) if cl else None}
        rep["kinds"][kind] = decide(kind, r, earlier.get(kind))
        rep["kinds"][kind]["clean_guesses"] = r["clean_guesses"]
    # stretches: by seconds on the marked stretch; policy is fixed (no-music at mission start only, keep untestable)
    for j, kind in enumerate(MK.SPANS):
        gs_ = us_ = both = 0.0
        for seed in seeds:
            for i, m in enumerate(ms):
                t = m["times"][inside(m)]
                ing, inu = np.zeros(len(t), bool), np.zeros(len(t), bool)
                for a, b in dec[(seed, i)][kind]:
                    ing |= (t >= a) & (t <= b)
                for x in m["marks"]:
                    if x["kind"] == kind and x.get("t_end") is not None:
                        inu |= (t >= float(x["t"])) & (t <= float(x["t_end"]))
                gs_ += ing.sum(); us_ += inu.sum(); both += (ing & inu).sum()
        tot = sum(m["t1"] - m["t0"] for m in ms) * MK.HZ
        rep["kinds"][kind] = {"verdict": "mission start only, weight 0.3 (owner; B1b)" if kind == "nothing" else "drop",
                              "weight": 0.3 if kind == "nothing" else 0.0,
                              "precision_by_seconds": float(both / gs_) if gs_ else None,
                              "chance_by_seconds": float((us_ / tot)) if tot else None,
                              "note": "fails this rule's own test (20 stretches, 2 user marks at a mission start); kept by owner decision"
                              if kind == "nothing" else "3 user marks: untestable"}
    # live marker's guess density (files in review/marks_rough), beside the held-out one
    dens = {}
    for p in glob.glob(os.path.join(HERE, "review", "marks_rough", "*.json")):
        for x in json.load(open(p, encoding="utf-8")).get("marks") or []:
            dens[x.get("kind")] = dens.get(x.get("kind"), 0) + 1
    rep["live_marker_guesses_in_review_marks_rough"] = dens
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "guess_check_dry.json" if dry else "guess_check.json")
    json.dump(G.rnd(rep, 4), open(out, "w", encoding="utf-8"), indent=1)
    return rep


def HZ_SEC(MK):
    return MK.HZ


def _decode(MK, p, times, min_p):
    out = {}
    for k, kind in enumerate(MK.POINTS):
        ts = []
        for i in MK.peaks(p[:, k], len(times)):
            if p[i, k] < min_p:
                break
            ts.append(float(times[i]))
        out[kind] = sorted(ts)
    for j, kind in enumerate(MK.SPANS):
        on = p[:, len(MK.POINTS) + j] >= min_p
        sp, i = [], 0
        while i < len(on):
            if on[i]:
                e = i
                while e + 1 < len(on) and on[e + 1]:
                    e += 1
                if (e - i) / MK.HZ >= 6.0:
                    sp.append((float(times[i]), float(times[e])))
                i = e + 1
            else:
                i += 1
        out[kind] = sp
    return out


def weights_for_training(path: str | None = None) -> dict:
    """{kind: weight} for mark_reward (the one-line wiring): only 'use' kinds and no-music; {} if the file is missing or stale."""
    p = path or os.path.join(OUT_DIR, "guess_check.json")
    try:
        d = json.load(open(p, encoding="utf-8"))
    except Exception as ex:
        print(f"[guess_check] WARNING: no usable {p} ({ex!r}): guesses are OFF", file=sys.stderr, flush=True)
        return {}
    if d.get("signature", {}) != signature():                 # the marks, or the marker itself, changed
        print("[guess_check] WARNING: guess_check.json is stale (the marks or the marker changed since): guesses are OFF; rerun guess_check",
              file=sys.stderr, flush=True)
        return {}
    return {k: v["weight"] for k, v in d["kinds"].items() if v.get("weight", 0) > 0}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) > 1 and sys.argv[1] == "dry":
        r = main(True)
    else:
        from .gpu import job
        with job("guess check (leave one mission out)", need_mb=1500):
            r = main(False)
    for k, v in r["kinds"].items():
        print(k, json.dumps(G.rnd(v, 3), ensure_ascii=False)[:400])
