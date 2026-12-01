"""Training-data audit (2026-11-30).

    python -m conductor.audit            # is what the AI is told what you heard? (reads only)
    python -m conductor.audit compare    # train with / without the faulty ratings, score on clean ones (saves nothing)
"""
from __future__ import annotations

import collections
import json
import os
import sys

import numpy as np

from . import ab, planmodel as pm, routes

REV = os.path.join(ab.HERE, "review")
CLEAN_FROM = "2026-11-30T23:25"          # ratings of sets rendered by the fixed code count as clean


def _raw():
    return json.load(open(os.path.join(ab.AB, "answers.json"), encoding="utf-8"))


def _clean_ids(raw) -> set:
    """Sets rated whose every layered option has a render record and no fault."""
    flt, out = ab.faulty(), set()
    for a in raw:
        if a.get("kind") != "quad" or not a.get("verdict") or str(a.get("at") or "") < CLEAN_FROM:
            continue
        q = a["quad"]
        ok = q["id"] not in flt
        for k, o in enumerate(q["options"]):
            st = o["steps"][0]["style"]; routes.register_gen(st)
            if st in routes.LAYER_STYLES:
                S = (q.get("stems") or [None] * 9)[k]
                ok = ok and bool(S and S.get("code")) and os.path.exists(os.path.join(REV, q["clips"][k][:-4] + ".json"))
        if ok:
            out.add(q["id"])
    return out


def check() -> None:
    raw = _raw()
    quads = [a for a in raw if a.get("kind") == "quad"]
    done = {a["quad"]["id"] for a in quads}
    waiting = [q for q in json.load(open(os.path.join(ab.AB, "quads.json"), encoding="utf-8")) if q["id"] not in done]
    lib = ab.training_library(); by = {t.title: t for t in lib.tracks}
    say = lambda ok, t: print(("OK    " if ok else "FAULT ") + t, flush=True)

    # 1 waiting sets: record beside every clip, same layers as the page plays, hooks whole and on the bar
    c = collections.Counter(); codes = collections.Counter()
    from . import hooks
    for q in waiting:
        for k, o in enumerate(q["options"]):
            st = o["steps"][0]["style"]; routes.register_gen(st); c["options"] += 1
            p = os.path.join(REV, q["clips"][k])
            c["clip missing"] += not os.path.exists(p)
            S = (q.get("stems") or [None] * 9)[k]
            lay = st in routes.LAYER_STYLES
            if lay and not S:
                c["layered without layers"] += 1
            rec = None
            if os.path.exists(p[:-4] + ".json"):
                rec = json.load(open(p[:-4] + ".json", encoding="utf-8")); codes[rec["code"]] += 1
            else:
                c["no render record"] += 1
            if rec and S and json.dumps(rec["layers"], sort_keys=True) != json.dumps(S, sort_keys=True):
                c["record differs from what the page plays"] += 1
            if rec and any(json.dumps(routes.as_route(rec["route"])[f_], sort_keys=True) != json.dumps(routes.as_route(o)[f_], sort_keys=True) for f_ in ("a", "t_out", "steps")):
                c["record is for another route"] += 1
            if not S:
                continue
            c["layered"] += 1
            d = os.path.join(os.path.dirname(p), S["dir"])
            c["layer file missing"] += not all(os.path.exists(os.path.join(d, f)) for f in ["ctx.ogg"] + [l["file"] for l in S["lanes"]])
            seen = {p_["lane"] for p_ in pm.heard({"quad": q, "guard": False}, k)}
            c["layer the AI can't see"] += any(l["lane"] not in seen and not l["mute"] for l in S["lanes"])
            L = routes.LEAD_STYLES[st]
            for l in S["lanes"]:
                on = [x for x, v in l["pts"] if v > 0]
                if l["lane"] in ("A hook", "B hook") and on and not l["mute"]:
                    x0 = min(on) * L
                    c["hook off its bar"] += abs(x0 - round(x0)) > 0.1
                    T = by.get(o["a"] if l["lane"] == "A hook" else o["steps"][0]["b"])
                    h = T and hooks.near(T, o["t_out"] if l["lane"] == "A hook" else o["steps"][0].get("land", 0.0))
                    if h:
                        c["hook cut short"] += (max(on) - min(on)) * S["dur"] < float(h["len"]) * 0.9
                    c["hook still up at the landing"] += l["pts"][-1][1] > 0.02
                if l["lane"] == "B sound" and l["mult"] and max(l["mult"]) < 0.05:
                    c["B sound silenced"] += 1
    print(f"-- waiting: {len(waiting)} sets, {c['options']} options, {c['layered']} layered; code {dict(codes)}")
    for t in ("clip missing", "layered without layers", "layer file missing", "no render record", "record differs from what the page plays",
              "record is for another route", "layer the AI can't see", "hook off its bar", "hook cut short", "hook still up at the landing", "B sound silenced"):
        say(not c[t], f"{t}: {c[t]}")

    # 2 ratings
    ids = collections.Counter(a["quad"]["id"] for a in quads)
    print(f"-- ratings: {len(quads)} sets")
    say(not [i for i, n in ids.items() if n > 1], f"sets saved twice: {sum(n > 1 for n in ids.values())}")
    try:
        fix = json.load(open(os.path.join(ab.AB, "corrections.json"), encoding="utf-8"))
    except (OSError, ValueError):
        fix = {}
    lost = [a for a in quads if a.get("at") in fix and any(a["verdict"].get(k) != v for k, v in fix[a["at"]]["verdict"].items())]
    say(not lost, f"corrections not in the file: {len(lost)} of {len(fix)}")
    flt = ab.faulty(); nz = ab.noisy()
    leak = sum(1 for a in quads for x, y in ab.training_pairs(a, nz) if {x, y} & flt.get(a["quad"]["id"], set()))
    say(not leak, f"faulty options still in training: {leak} ({sum(map(len, flt.values()))} left out)")

    # 3 does each trainer read the Good/Close/Bad answers?
    v = [a for a in quads if a.get("verdict")]
    print(f"-- Good/Close/Bad sets: {len(v)}")
    npair = sum(len(ab.training_pairs(a, nz)) for a in v)
    print(f"      taste model: {npair} comparisons from them")
    nob = sum(a.get("best") is None for a in v)
    say(not nob, f"sets the critic and plan-model trainers skip (they look for best/worst): {nob}")

    # 4 the game's picture of a blend (before rendering) against the one the AI trains on (as heard)
    G, n, diff = collections.Counter(), 0, []
    for a in v:
        for k, o in enumerate(a["quad"]["options"]):
            h = pm.heard(a, k) or (pm.plan_of(o, (a["quad"].get("plans") or [None] * 9)[k]) if (a["quad"].get("plans") or [None] * 9)[k] else None)
            st = o["steps"][0]["style"]; routes.register_gen(st)
            if st not in routes.LAYER_STYLES or not h:
                continue
            g = routes.layer_plan(st, True); n += 1
            fh, fg = pm.features(o, h, {}), pm.features(o, g, {})
            diff.append(float(np.mean(np.abs(fh - fg) > 0.1)))
            nh, ng = {p["lane"] for p in h}, {p["lane"] for p in g}
            G.update(nh - ng); G.update("planned, never heard: " + x for x in ng - nh)
    if n:
        print(f"-- game's view against what was heard, {n} rated layered options: {100 * np.mean(diff):.0f}% of the recipe features differ")
        for t, m in G.most_common(10):
            print(f"      {m:4} of {n}  {t}" + ("" if t.startswith("planned") else "  (the game doesn't know it will be there)"))
    print(f"-- clean sets rated so far: {len(_clean_ids(raw))}")


def compare() -> None:
    """Taste model with and without the faulty ratings. Same clean test comparisons for both; saves nothing."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    raw = _raw(); lib = ab.training_library(); by = {t.title: t for t in lib.tracks}
    clean, flt = _clean_ids(raw), ab.faulty()

    def rows(use):
        ab.USE_FAULTY = use
        try:
            return [r for r in ab.labelled(lib) if r["a"] in by and r["b"] in by]
        finally:
            ab.USE_FAULTY = False

    nz = ab.noisy()
    res = {}
    wt = {use: ab.taste_pairs(rows(use)) for use in (False, True)}
    at_ok = {a["at"] for a in raw if a.get("kind") == "quad" and a["quad"]["id"] in clean}
    bad_at = {a["at"] for a in raw if a.get("kind") == "quad" and a["quad"]["id"] in flt}
    cache = {}

    def fv(r):
        if id(r) not in cache:
            cache[id(r)] = ab._feat(by, r)
        return cache[id(r)]

    def run(pairs, test, seeds=3):
        keys = sorted({k for a, b, _, _ in pairs + test for k in (*fv(a), *fv(b))})
        vec = lambda r: np.array([fv(r).get(k, 0.0) for k in keys])
        T = np.array([vec(a) - vec(b) for a, b, _, _ in test]); Tg = np.array([g for *_, g in test])
        D = np.array([vec(a) - vec(b) for a, b, _, _ in pairs]); W = np.array([w for _, _, w, _ in pairs]); Gp = np.array([g for *_, g in pairs])
        hit = np.zeros((seeds, len(T)))
        for s in range(seeds):
            for f in range(5):
                te = (Tg + s) % 5 == f
                if not te.any():
                    continue
                tr = ~np.isin(Gp, Tg[te])                    # never train on a moment it is tested on
                X, y, w = np.vstack([D[tr], -D[tr]]), np.r_[np.ones(tr.sum()), np.zeros(tr.sum())], np.r_[W[tr], W[tr]]
                m = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05, l2_regularization=1.0, random_state=s).fit(X, y, sample_weight=w)
                hit[s, te] = m.predict_proba(T[te])[:, 1] > 0.5
        return hit.mean(0)

    key = lambda p: (p[0].get("_at"), str(p[0].get("steps")), str(p[1].get("steps")))
    for name, want in (("clean new ratings", lambda p: p[0].get("_at") in at_ok),
                       ("other Good/Close/Bad ratings with no known fault", lambda p: str(p[0].get("_at") or "") >= "2026-11-28" and p[0].get("_at") not in bad_at)):
        test = [p for p in wt[False] if p[2] >= 0 and p[0].get("w") == 2.0 and want(p)]
        print(f"-- tested on {name}: {len(test)} comparisons", flush=True)
        if len(test) < 40:
            print("   too few to tell; needs 40 or more"); continue
        h0, h1 = run(wt[False], test), run(wt[True], test)
        d = h0 - h1; g = np.array([p[3] for p in test]); ug = np.unique(g); rng = np.random.default_rng(0)
        bs = [np.mean(np.concatenate([d[g == u] for u in rng.choice(ug, len(ug))])) for _ in range(2000)]
        print(f"   without faulty {100 * h0.mean():.1f}%   with {100 * h1.mean():.1f}%   difference {100 * d.mean():+.1f} points "
              f"(95% range {100 * np.percentile(bs, 2.5):+.1f} to {100 * np.percentile(bs, 97.5):+.1f})", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    compare() if len(sys.argv) > 1 and sys.argv[1] == "compare" else check()
