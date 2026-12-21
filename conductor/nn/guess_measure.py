"""guess1219: how accurate are the marker's guesses? (plan C6, 2026-12-19). Analysis only: no model is run, nothing is trained,
no GPU is used; reads review/marks, review/marks_rough, cache/nn/marker/check.json, cache/nn/holdout.json,
cache/nn/song_struct.pkl and cache/nn/guess1219_telemetry.json (guess1219_prep.py).

What the data allows
  The marker in models/marker.pt (v2, 2026-12-18 20:54) was trained on every mark of all five marked missions, so its
  guesses cannot be tested against marks it never saw without training (leave-one-mission-out: later).
  But review/marks_rough still holds the guesses an EARLIER marker (v1, 2026-12-18 02:03, trained on two missions:
  12-12_184526 m2 and 12-15_202916 m0) made at 10:46 on three missions the user marked AFTER that (12-14_230004 m0,
  12-15_195326 m0 and m2). Those are guesses against marks that marker never saw: test A.
  The user saw those guesses on the marking page while marking (dashed; A keeps one, Delete drops one), so every guess
  also has a fate: adopted / dismissed / left untouched.

    python cache/nn/guess1219_measure.py        -> cache/nn/guess1219_result.json
"""
from __future__ import annotations

import glob
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NN = os.path.join(HERE, "cache", "nn")
OUT = os.path.join(NN, "guess1219_result.json")
PAD = 5.0                                    # mark_reward.PAD: the marked stretch = first mark - PAD .. last mark + PAD
HZ = 2.0
POINTS = ("hit", "drop", "build", "calm", "song")
SPANS = ("nothing", "keep")
TEST_A = (("darktide_2026-12-14_230004", 0), ("darktide_2026-12-15_195326", 0), ("darktide_2026-12-15_195326", 2))
V1_TRAINED_ON = (("darktide_2026-12-12_184526", 2), ("darktide_2026-12-15_202916", 0))
N_SHIFT, N_BOOT = 5000, 5000
HOT_NEAR, HOT_HOLD_S = 8.0, 1.0              # plan B1 / dev feedback.arrival: 8+ within 20 m, held 1 s = enemies arrive
START_S, MIN_S = 60.0, 4.0                   # plan B1b as built in the dev copy: first 60 s of a mission; under 4 s dropped
RNG = np.random.default_rng(1219)


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


# ── data ────────────────────────────────────────────────────────────────────────────────────────────────────
def user_marks() -> dict:
    """{(rec, mission): {"marks": [...], "dismissed": set, "t0", "t1"}} (kind "wrong" left out, as mark_reward does)."""
    out = {}
    for p in sorted(glob.glob(os.path.join(HERE, "review", "marks", "*.json"))):
        if p.endswith((".audition.json", ".verdicts.json")):
            continue
        d = jload(p)
        if not isinstance(d, dict) or not isinstance(d.get("marks"), list):
            continue
        ms = sorted([m for m in d["marks"] if m.get("kind") in POINTS + SPANS], key=lambda m: m["t"])
        if not ms:
            continue
        out[(d["recording"], int(d["mission"]))] = {
            "marks": ms, "dismissed": set(d.get("rough_dismissed") or []),
            "t0": ms[0]["t"] - PAD, "t1": max(float(m.get("t_end") or m["t"]) for m in ms) + PAD}
    return out


def guesses() -> dict:
    """{(rec, mission): [guess]} of every file in review/marks_rough."""
    out = {}
    for p in sorted(glob.glob(os.path.join(HERE, "review", "marks_rough", "*.json"))):
        d = jload(p)
        out[(d["recording"], int(d["mission"]))] = {"marks": d.get("marks") or [], "mtime": os.path.getmtime(p)}
    return out


def bars() -> np.ndarray:
    """One bar of every library song, s (feedback._song: the median downbeat gap), sorted."""
    S = pickle.load(open(os.path.join(NN, "song_struct.pkl"), "rb"))
    out = []
    for st in S.values():
        db = np.asarray(st["db"], np.float64)
        if len(db) > 8:
            out.append(float(np.median(np.diff(db))))
    return np.sort(np.array(out))


# ── matching ────────────────────────────────────────────────────────────────────────────────────────────────
def nearest(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """|distance| from every a to its nearest b (inf if b is empty)."""
    a, b = np.asarray(a, np.float64), np.sort(np.asarray(b, np.float64))
    if not len(b) or not len(a):
        return np.full(len(a), np.inf)
    i = np.clip(np.searchsorted(b, a), 1, len(b) - 1) if len(b) > 1 else np.zeros(len(a), int)
    if len(b) == 1:
        return np.abs(a - b[0])
    return np.minimum(np.abs(a - b[i - 1]), np.abs(a - b[i]))


class Tol:
    """A tolerance: a fixed +/- s, or "bar": +/- one bar of a library song drawn at random (the share of songs whose
    bar is at least the distance = what training's +/- 1 bar rule gives on average over its songs)."""
    def __init__(self, s=None, bar=None):
        self.s, self.bar = s, bar

    def w(self, d: np.ndarray) -> np.ndarray:
        d = np.asarray(d, np.float64)
        if self.bar is None:
            return (d <= self.s).astype(np.float64)
        return 1.0 - np.searchsorted(self.bar, d, side="left") / len(self.bar)


def shift_stats(sets: list, tol: Tol, n: int = N_SHIFT):
    """sets: [(guess times, mark times, t0, t1)] per mission. Observed pooled precision / recall, and the same with the
    guesses of each mission moved by a random offset (wrapped inside its marked stretch): chance."""
    def pr(shifts):
        gp = gn = rp = rn = 0.0
        for (g, u, t0, t1), s in zip(sets, shifts):
            L = t1 - t0
            gg = t0 + np.mod(g - t0 + s, L)
            gp += tol.w(nearest(gg, u)).sum(); gn += len(gg)
            rp += tol.w(nearest(u, gg)).sum(); rn += len(u)
        return gp / max(gn, 1e-9), rp / max(rn, 1e-9)
    obs = pr([0.0] * len(sets))
    ch = np.array([pr([RNG.uniform(20.0, (t1 - t0) - 20.0) for _, _, t0, t1 in sets]) for _ in range(n)])
    return {"precision": obs[0], "precision_chance": float(ch[:, 0].mean()),
            "precision_chance_95": [float(np.percentile(ch[:, 0], 2.5)), float(np.percentile(ch[:, 0], 97.5))],
            "precision_p": float((1 + (ch[:, 0] >= obs[0] - 1e-12).sum()) / (n + 1)),
            "recall": obs[1], "recall_chance": float(ch[:, 1].mean()),
            "recall_chance_95": [float(np.percentile(ch[:, 1], 2.5)), float(np.percentile(ch[:, 1], 97.5))],
            "recall_p": float((1 + (ch[:, 1] >= obs[1] - 1e-12).sum()) / (n + 1))}


def boot(sets: list, tol: Tol, n: int = N_BOOT):
    """95 % bootstrap intervals of the pooled precision (guesses resampled inside each mission) and recall (marks
    resampled inside each mission)."""
    wp = [tol.w(nearest(g, u)) for g, u, _, _ in sets]
    wr = [tol.w(nearest(u, g)) for g, u, _, _ in sets]
    def ci(ws):
        ws = [w for w in ws if len(w)]
        if not ws:
            return [None, None]
        tot = sum(len(w) for w in ws)
        v = np.zeros(n)
        for w in ws:
            v += w[RNG.integers(0, len(w), (n, len(w)))].sum(1)
        v /= tot
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"precision_95": ci(wp), "recall_95": ci(wr)}


def rnd(x, k=3):
    if isinstance(x, dict):
        return {a: rnd(b, k) for a, b in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(b, k) for b in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), k)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


# ── crowd ───────────────────────────────────────────────────────────────────────────────────────────────────
def foe_at(tel: dict, rec: str, mi: int):
    z = tel.get(rec)
    if not z or mi >= len(z["missions"]) or z["foe20"][mi] is None:
        return None, None
    v = np.array([np.nan if x is None else x for x in z["foe20"][mi]], np.float64)
    return z["missions"][mi][0] + np.arange(len(v)) / HZ, v


def crowd(tel, rec, mi, a, b) -> dict:
    """foe_20 over [a, b]: mean, share of seconds at 8+, and the first time 8+ is held 1 s (enemies arrive)."""
    t, v = foe_at(tel, rec, mi)
    if t is None:
        return {"known": False}
    sel = (t >= a) & (t <= b) & ~np.isnan(v)
    if not sel.any():
        return {"known": False}
    tt, vv = t[sel], v[sel]
    hot = vv >= HOT_NEAR
    n = int(round(HOT_HOLD_S * HZ)) + 1                      # 1 s held on a 2-per-second grid = 3 samples in a row
    arr = None
    for i in range(len(hot) - n + 1):
        if hot[i:i + n].all():
            arr = float(tt[i])
            break
    return {"known": True, "mean": float(vv.mean()), "max": float(vv.max()), "hot_share": float(hot.mean()), "arrive": arr}


def drop_way(tel, rec, mi, t) -> str:
    """mark_reward.drop_way on the raw foe_20 (an approximation of the training strip's crowd column): "out" when fewer
    than 6 are near on average over the next 8 s and under 60 % of the 4 s before, else "in"."""
    tt, v = foe_at(tel, rec, mi)
    if tt is None:
        return "in"
    bef, aft = v[(tt >= t - 4) & (tt <= t)], v[(tt >= t) & (tt <= t + 8)]
    if not len(bef) or not len(aft) or np.isnan(bef).all() or np.isnan(aft).all():
        return "in"
    before, after = np.nanmean(bef), np.nanmean(aft)
    return "out" if after < 6.0 and after < 0.6 * max(before, 1e-6) else "in"


# ── the parts of the report ─────────────────────────────────────────────────────────────────────────────────
def provenance(um, gs) -> dict:
    out = {"marker_v2_file": "models/marker.pt", "marker_v2_trained_on": "all marks of all 5 marked missions (marker.train: the "
           "whole marked stretch t0..t1 of every marked() mission, no held-out share)",
           "marked_missions": [{"mission": f"{r} m{k}", "marks": len(v["marks"]),
                                "minutes_marked": round((v["t1"] - v["t0"]) / 60, 1)} for (r, k), v in sorted(um.items())],
           "user_marks_total": sum(len(v["marks"]) for v in um.values())}
    try:                                                     # the checkpoint's own record (metadata only; the net is not run)
        import torch
        ck = torch.load(os.path.join(HERE, "models", "marker.pt"), map_location="cpu", weights_only=False)
        out["marker_v2_checkpoint_says"] = {"missions": list(ck.get("missions") or []), "marks": int(ck.get("marks") or 0)}
    except Exception as e:                                   # noqa: BLE001
        out["marker_v2_checkpoint_says"] = f"not read: {type(e).__name__}"
    import time
    out["stale_v1_guess_files"] = [{"mission": f"{r} m{k}", "guesses": len(gs[(r, k)]["marks"]),
                                    "written": time.strftime("%Y-%m-%d %H:%M", time.localtime(gs[(r, k)]["mtime"]))}
                                   for r, k in TEST_A if (r, k) in gs]
    out["v1_trained_on"] = [f"{r} m{k}" for r, k in V1_TRAINED_ON]
    return out


def test_a(um, gs, tel, B) -> dict:
    tols = {"bar_mix": Tol(bar=B), "2.0s": Tol(2.0), "1.4s_p10_bar": Tol(float(np.percentile(B, 10))),
            "3.1s_p90_bar": Tol(float(np.percentile(B, 90))), "4.0s_marker_own": Tol(4.0)}
    res = {"missions": [], "fate": {}, "points": {}, "confusion_2s": {}, "by_confidence": {}, "nothing": {}}
    per = {}
    for rec, mi in TEST_A:
        u, g = um[(rec, mi)], gs[(rec, mi)]["marks"]
        uid = {m["id"]: m for m in u["marks"]}
        own = [m for m in u["marks"] if m["id"] not in {x["id"] for x in g}]
        for x in g:
            x["fate"] = "adopted" if x["id"] in uid else "dismissed" if x["id"] in u["dismissed"] else "left"
            x["inside"] = u["t0"] <= x["t"] <= u["t1"]
        per[(rec, mi)] = (u, g, own)
        res["missions"].append({"mission": f"{rec} m{mi}", "stretch_min": round((u["t1"] - u["t0"]) / 60, 2),
                                "user_marks": len(u["marks"]), "user_marks_made_from_a_guess": len(u["marks"]) - len(own),
                                "guesses": len(g), "guesses_outside_stretch": sum(not x["inside"] for x in g),
                                "dismissed": len(u["dismissed"])})
    for kind in ("build", "hit", "nothing"):
        f = {"adopted": 0, "dismissed": 0, "left": 0}
        for u, g, own in per.values():
            for x in g:
                if x["kind"] == kind:
                    f[x["fate"]] += 1
        f["n"] = sum(f.values())
        res["fate"][kind] = f
    # point kinds: guess of kind k vs the user's marks of kind k
    for kind in ("build", "hit"):
        row = {}
        for name, which in (("vs_all_user_marks", "all"), ("vs_marks_the_user_made_unprompted", "own")):
            sets = []
            for (rec, mi), (u, g, own) in per.items():
                gg = np.array([x["t"] for x in g if x["kind"] == kind and x["inside"] and (which == "all" or x["fate"] != "adopted")])
                src = u["marks"] if which == "all" else own
                uu = np.array([m["t"] for m in src if m["kind"] == kind])
                sets.append((gg, uu, u["t0"], u["t1"]))
            row[name] = {"guesses": int(sum(len(s[0]) for s in sets)), "user_marks": int(sum(len(s[1]) for s in sets)),
                         "per_mission": [{"guesses": len(s[0]), "user_marks": len(s[1]),
                                          "precision_2s": float(Tol(2.0).w(nearest(s[0], s[1])).mean()) if len(s[0]) else None,
                                          "recall_2s": float(Tol(2.0).w(nearest(s[1], s[0])).mean()) if len(s[1]) else None} for s in sets]}
            for tn, tol in tols.items():
                st = shift_stats(sets, tol)
                st.update(boot(sets, tol))
                row[name][tn] = st
        # LOOSE rule: a "drop out" mark counts as a calm mark, a "drop in" stays a drop. Guesses hold neither.
        res["points"][kind] = row
    # what kind of user mark sits within 2 s of a guess (any kind), with chance
    for kind in ("build", "hit"):
        c = {}
        for uk in POINTS + ("any",):
            sets = []
            for (rec, mi), (u, g, own) in per.items():
                gg = np.array([x["t"] for x in g if x["kind"] == kind and x["inside"]])
                uu = np.array([m["t"] for m in u["marks"] if (m["kind"] == uk or (uk == "any" and m["kind"] in POINTS))])
                sets.append((gg, uu, u["t0"], u["t1"]))
            st = shift_stats(sets, Tol(2.0), 2000)
            c[uk] = {"share_of_guesses": st["precision"], "chance": st["precision_chance"], "p": st["precision_p"]}
        res["confusion_2s"][kind] = c
    # fate x "a user mark of the kind within 2 s / within a bar of a random library song"
    res["fate_by_match"] = {}
    for kind in ("build", "hit"):
        tab = {}
        for (rec, mi), (u, g, own) in per.items():
            uu = np.array([m["t"] for m in u["marks"] if m["kind"] == kind])
            for x in g:
                if x["kind"] == kind:
                    d = float(nearest([x["t"]], uu)[0])
                    t_ = tab.setdefault(x["fate"], {"n": 0, "matched_2s": 0, "matched_bar_mix": 0.0})
                    t_["n"] += 1; t_["matched_2s"] += int(d <= 2.0); t_["matched_bar_mix"] += float(tols["bar_mix"].w([d])[0])
        res["fate_by_match"][kind] = tab
    # the mission the user went through the guesses on most fully (13 deleted): 12-14_230004 m0
    u, g, own = per[TEST_A[0]]
    uu = np.array([m["t"] for m in u["marks"] if m["kind"] == "build"])
    gb = [x for x in g if x["kind"] == "build"]
    res["most_reviewed_mission_builds"] = {"mission": "%s m%d" % TEST_A[0], "guesses": len(gb),
                                           "deleted_by_the_user": sum(x["fate"] == "dismissed" for x in gb),
                                           "kept_as_the_users": sum(x["fate"] == "adopted" for x in gb),
                                           "untouched": sum(x["fate"] == "left" for x in gb),
                                           "with_a_user_build_within_2s": int((nearest([x["t"] for x in gb], uu) <= 2.0).sum())}
    # is the marker's own confidence worth anything?
    for kind in ("build", "hit"):
        ps, ok, fate = [], [], []
        for (rec, mi), (u, g, own) in per.items():
            uu = np.array([m["t"] for m in u["marks"] if m["kind"] == kind])
            for x in g:
                if x["kind"] == kind and x["inside"]:
                    ps.append(x["p"]); ok.append(float(nearest([x["t"]], uu)[0] <= 2.0)); fate.append(x["fate"])
        ps, ok = np.array(ps), np.array(ok)
        hi = ps >= np.median(ps)
        dis = np.array([f == "dismissed" for f in fate])
        res["by_confidence"][kind] = {"median_p": float(np.median(ps)), "precision_2s_p_above_median": float(ok[hi].mean()),
                                      "precision_2s_p_below_median": float(ok[~hi].mean()), "n_above": int(hi.sum()), "n_below": int((~hi).sum()),
                                      "mean_p_matched": float(ps[ok > 0].mean()) if (ok > 0).any() else None,
                                      "mean_p_unmatched": float(ps[ok == 0].mean()) if (ok == 0).any() else None,
                                      "mean_p_dismissed": float(ps[dis].mean()) if dis.any() else None}
    # no-music stretches, by seconds
    rows, gsec = [], 0.0
    inter_tot = us_tot = 0.0
    ch_sets = []
    for (rec, mi), (u, g, own) in per.items():
        a0 = tel[rec]["missions"][mi][0]
        b0 = tel[rec]["missions"][mi][1]
        us = [(m["t"], m["t_end"], m["id"]) for m in u["marks"] if m["kind"] == "nothing" and m.get("t_end") is not None]
        gg = [(x["t"], x["t_end"]) for x in g if x["kind"] == "nothing"]
        for x in g:
            if x["kind"] != "nothing":
                continue
            ov = sum(max(0.0, min(x["t_end"], b) - max(x["t"], a)) for a, b, _ in us)
            cr = crowd(tel, rec, mi, x["t"], x["t_end"])
            took = next((m for m in u["marks"] if m["id"] == x["id"]), None)
            rows.append({"mission": f"{rec} m{mi}", "id": x["id"], "t": x["t"], "len_s": round(x["t_end"] - x["t"], 1), "p": x["p"],
                         "fate": x["fate"], "share_inside_a_user_no_music_mark": round(ov / (x["t_end"] - x["t"]), 3),
                         "user_made_it": None if took is None else {"t": took["t"], "len_s": round(took["t_end"] - took["t"], 1),
                                                                    "start_moved_s": round(took["t"] - x["t"], 2)},
                         "s_from_mission_start": round(x["t"] - a0, 1), "s_before_mission_end": round(b0 - x["t_end"], 1),
                         "crowd": cr})
            gsec += x["t_end"] - x["t"]; inter_tot += ov
        us_tot += sum(b - a for a, b, _ in us)
        ch_sets.append((gg, [(a, b) for a, b, _ in us], u["t0"], u["t1"]))
    def cover(shifts):
        num = den = 0.0
        for (gg, us, t0, t1), s in zip(ch_sets, shifts):
            grid = np.arange(t0, t1, 0.5)
            inu = np.zeros(len(grid), bool)
            for a, b in us:
                inu |= (grid >= a) & (grid <= b)
            L = t1 - t0
            for a, b in gg:
                gt = t0 + np.mod(np.arange(a, b, 0.5) - t0 + s, L)
                num += inu[np.clip(((gt - t0) / 0.5).astype(int), 0, len(grid) - 1)].sum() * 0.5
                den += (b - a)
        return num / max(den, 1e-9)
    chv = np.array([cover([RNG.uniform(30.0, (t1 - t0) - 30.0) for _, _, t0, t1 in ch_sets]) for _ in range(2000)])
    res["nothing"] = {"guesses": rows, "guessed_s": round(gsec, 1), "user_marked_s": round(us_tot, 1),
                      "precision_by_seconds": round(inter_tot / max(gsec, 1e-9), 3), "precision_by_seconds_chance": round(float(chv.mean()), 3),
                      "precision_by_seconds_p": round(float((1 + (chv >= inter_tot / max(gsec, 1e-9)).sum()) / 2001), 4),
                      "recall_by_seconds": round(inter_tot / max(us_tot, 1e-9), 3),
                      "note": "the user's no-music marks on these missions were mostly made by adjusting these same guesses, so "
                              "the overlap is not independent; the fate column is the cleaner reading"}
    res["tolerances"] = {"bar_mix": "one bar of a library song drawn at random (855 songs: p10 %.2f, median %.2f, p90 %.2f s)"
                                    % tuple(np.percentile(B, [10, 50, 90]))}
    return res


def density(um, gs, tel) -> dict:
    """Marks per minute, per kind: the user's (marked stretches), v1 guesses on the same three stretches, v2 guesses on
    the unmarked missions (not the ship)."""
    out = {}
    umin = sum(v["t1"] - v["t0"] for v in um.values()) / 60
    uc = {k: 0 for k in POINTS + SPANS + ("drop in", "drop out")}
    usec = {k: 0.0 for k in SPANS}
    for (rec, mi), v in um.items():
        for m in v["marks"]:
            uc[m["kind"]] += 1
            if m["kind"] == "drop":
                w = m.get("way") if m.get("way") in ("in", "out") else drop_way(tel, rec, mi, m["t"])
                uc["drop " + w] += 1
            if m["kind"] in SPANS and m.get("t_end") is not None:
                usec[m["kind"]] += m["t_end"] - m["t"]
    out["user"] = {"minutes": round(umin, 1), "count": uc, "per_min": {k: round(c / umin, 3) for k, c in uc.items()},
                   "stretch_seconds": {k: round(s, 1) for k, s in usec.items()},
                   "stretch_share_of_time": {k: round(s / (umin * 60), 4) for k, s in usec.items()},
                   "drop_way_note": "no mark carries a way yet; in/out worked out from raw foe_20 with mark_reward.drop_way's rule (approximation)"}
    amin = sum(um[k]["t1"] - um[k]["t0"] for k in TEST_A) / 60
    ac, asec = {k: 0 for k in ("build", "hit", "nothing")}, 0.0
    auc_ = {k: 0 for k in POINTS + SPANS}
    ausec = 0.0
    for k in TEST_A:
        for x in gs[k]["marks"]:
            if um[k]["t0"] <= x["t"] <= um[k]["t1"]:
                ac[x["kind"]] += 1
                if x["kind"] == "nothing":
                    asec += x["t_end"] - x["t"]
        for m in um[k]["marks"]:
            auc_[m["kind"]] += 1
            if m["kind"] == "nothing":
                ausec += m["t_end"] - m["t"]
    out["v1_guesses_on_test_a"] = {"minutes": round(amin, 1), "count": ac, "per_min": {k: round(c / amin, 3) for k, c in ac.items()},
                                   "nothing_share_of_time": round(asec / (amin * 60), 4),
                                   "user_same_stretches": {"count": auc_, "per_min": {k: round(c / amin, 3) for k, c in auc_.items()},
                                                           "nothing_share_of_time": round(ausec / (amin * 60), 4)}}
    # v2 on unmarked missions: every mission of the parsed recordings that is not the ship, not marked, and got a guess file
    vmin = 0.0
    vc, vsec = {k: 0 for k in ("build", "hit", "nothing")}, 0.0
    n_m = 0
    for (rec, mi), g in gs.items():
        z = tel.get(rec)
        if (rec, mi) in um or not z or mi >= len(z["missions"]):
            continue
        a, b = z["missions"][mi]
        if any(abs(a - h[0]) < 1 for h in z["hub"]) or not g["marks"]:
            continue
        n_m += 1
        vmin += (b - a) / 60
        for x in g["marks"]:
            vc[x["kind"]] += 1
            if x["kind"] == "nothing":
                vsec += x["t_end"] - x["t"]
    out["v2_guesses_on_unmarked_missions"] = {"missions": n_m, "minutes": round(vmin, 1), "count": vc,
                                              "per_min": {k: round(c / vmin, 3) for k, c in vc.items()},
                                              "nothing_share_of_time": round(vsec / (vmin * 60), 4),
                                              "note": "missions on the ship and missions with no guess at all are left out"}
    return out


def inventory(um, gs, tel) -> dict:
    """The guesses training really uses (mark_reward.rough_by_recording: build + nothing, not a held-out recording, not a
    marked mission), and the no-music ones under plan B1b."""
    hold = set(jload(os.path.join(NN, "holdout.json")).get("hold") or [])
    allc, usec_ = {}, {}
    rows, per_rec = [], {}
    hubc = {}
    for (rec, mi), g in sorted(gs.items()):
        if (rec, mi) in um:
            continue
        z = tel.get(rec)
        is_hub = bool(z and mi < len(z["missions"]) and any(abs(z["missions"][mi][0] - h[0]) < 1 for h in z["hub"]))
        used_rec = rec + ".jsonl" not in hold
        for x in g["marks"]:
            allc[x["kind"]] = allc.get(x["kind"], 0) + 1
            if is_hub:
                hubc[x["kind"]] = hubc.get(x["kind"], 0) + 1
            used = used_rec and x["kind"] in ("build", "nothing")
            if used:
                usec_[x["kind"]] = usec_.get(x["kind"], 0) + 1
                pr = per_rec.setdefault(rec, {"build": 0, "nothing": 0, "nothing_s": 0.0})
                pr[x["kind"]] += 1
            if x["kind"] != "nothing":
                continue
            a, b = z["missions"][mi]
            L = x["t_end"] - x["t"]
            if used:
                per_rec[rec]["nothing_s"] = round(per_rec[rec]["nothing_s"] + L, 1)
            ka, kb = max(x["t"], a), min(x["t_end"], a + START_S)          # B1b: the part in the first 60 s of the mission
            kept = 0.0 if is_hub else max(0.0, kb - ka)                    # (the ship is no place: airlock.places gives [])
            cut = kept
            if kept > 0:
                arr = crowd(tel, rec, mi, ka, kb).get("arrive")
                if arr is not None:
                    cut = max(0.0, arr - ka)
            cr = crowd(tel, rec, mi, x["t"], x["t_end"])
            rows.append({"rec": rec, "mission": mi, "id": x["id"], "t": x["t"], "len_s": round(L, 1), "p": x["p"], "used_in_training": used,
                         "hub": is_hub, "s_from_mission_start": round(x["t"] - a, 1), "s_before_mission_end": round(b - x["t_end"], 1),
                         "b1b_kept_s": round(kept, 1) if kept >= MIN_S else 0.0,
                         "b1b_kept_s_cut_at_arrival": round(cut, 1) if cut >= MIN_S else 0.0, "crowd": cr})
    def summ(rs):
        L = np.array([r["len_s"] for r in rs]) if rs else np.zeros(0)
        known = [r for r in rs if r["crowd"].get("known")]
        tot = float(L.sum())
        return {"stretches": len(rs), "seconds": round(tot, 1),
                "len_s": {"mean": round(float(L.mean()), 1), "median": round(float(np.median(L)), 1), "p90": round(float(np.percentile(L, 90)), 1),
                          "max": round(float(L.max()), 1)} if len(L) else None,
                "longer_than_52s_the_longest_user_mark": int((L > 52.0).sum()),
                "seconds_in_those": round(float(L[L > 52.0].sum()), 1) if len(L) else 0.0,
                "on_the_ship": sum(r["hub"] for r in rs),
                "start_in_first_60s": sum(0 <= r["s_from_mission_start"] < START_S and not r["hub"] for r in rs),
                "end_in_last_60s": sum(r["s_before_mission_end"] < 60 and not r["hub"] and not 0 <= r["s_from_mission_start"] < START_S for r in rs),
                "elsewhere": sum(not r["hub"] and not (0 <= r["s_from_mission_start"] < START_S) and not r["s_before_mission_end"] < 60 for r in rs),
                "b1b_survivors": sum(r["b1b_kept_s"] > 0 for r in rs), "b1b_seconds": round(sum(r["b1b_kept_s"] for r in rs), 1),
                "b1b_survivors_cut_at_arrival": sum(r["b1b_kept_s_cut_at_arrival"] > 0 for r in rs),
                "b1b_seconds_cut_at_arrival": round(sum(r["b1b_kept_s_cut_at_arrival"] for r in rs), 1),
                "crowd_known": len(known),
                "with_enemies_arriving_inside": sum(r["crowd"]["arrive"] is not None for r in known),
                "seconds_share_at_8plus_near": round(sum(r["crowd"]["hot_share"] * r["len_s"] for r in known) / max(1e-9, sum(r["len_s"] for r in known)), 3),
                "mean_near": round(sum(r["crowd"]["mean"] * r["len_s"] for r in known) / max(1e-9, sum(r["len_s"] for r in known)), 2)}
    # the user's real no-music marks, same measures
    urows = []
    for (rec, mi), v in sorted(um.items()):
        a, b = tel[rec]["missions"][mi]
        for m in v["marks"]:
            if m["kind"] in SPANS and m.get("t_end") is not None:
                urows.append({"rec": rec, "mission": mi, "kind": m["kind"], "t": m["t"], "len_s": round(m["t_end"] - m["t"], 1),
                              "made_from_a_guess": m["id"].startswith("rn"), "hub": False,
                              "s_from_mission_start": round(m["t"] - a, 1), "s_before_mission_end": round(b - m["t_end"], 1),
                              "b1b_kept_s": (lambda k_: round(k_, 1) if k_ >= MIN_S else 0.0)(max(0.0, min(m["t_end"], a + START_S) - max(m["t"], a))),
                              "b1b_kept_s_cut_at_arrival": 0.0, "crowd": crowd(tel, rec, mi, m["t"], m["t_end"])})
    # how often the crowd is at 8+ over whole (non-ship) missions: the base rate
    hot = tot = 0
    for rec, z in tel.items():
        if not z:
            continue
        for mi, (a, b) in enumerate(z["missions"]):
            if any(abs(a - h[0]) < 1 for h in z["hub"]) or z["foe20"][mi] is None:
                continue
            v = np.array([np.nan if x is None else x for x in z["foe20"][mi]], np.float64)
            v = v[~np.isnan(v)]
            hot += int((v >= HOT_NEAR).sum()); tot += len(v)
    used_rows = [r for r in rows if r["used_in_training"]]
    return {"all_guesses_on_unmarked_missions": {"count": allc, "total": sum(allc.values())},
            "on_the_ship": hubc,
            "used_in_training": {"count": usec_, "total": sum(usec_.values()), "recordings": len(per_rec), "per_recording": per_rec,
                                 "rule": "mark_reward.rough_by_recording: kinds build + nothing (CONDUCTOR_ROUGH_KINDS default), recording "
                                         "not in cache/nn/holdout.json hold, mission not marked by the user, not dismissed; weight 0.3, reward only"},
            "held_out_recordings_with_guesses": sorted({rec for (rec, mi), g in gs.items() if rec + ".jsonl" in hold and g["marks"] and (rec, mi) not in um}),
            "nothing_used_in_training": summ(used_rows), "nothing_all": summ(rows),
            "nothing_used_in_training_in_missions": summ([r for r in used_rows if not r["hub"]]),
            "nothing_used_in_training_on_the_ship": summ([r for r in used_rows if r["hub"]]),
            "ship_note": "pass 20 / 21 trained with CONDUCTOR_SKIP_HUB=1 (the ship is dropped by time), so guesses on the ship "
                         "met no training decision; only the in-mission ones acted",
            "user_no_music_marks": summ([r for r in urows if r["kind"] == "nothing"]),
            "user_no_music_rows": [r for r in urows if r["kind"] == "nothing"],
            "user_keep_rows": [r for r in urows if r["kind"] == "keep"],
            "base_rate_seconds_share_at_8plus_near": round(hot / max(1, tot), 3),
            "nothing_rows_used_in_training": used_rows}


def existing_check() -> dict:
    """cache/nn/marker/check.json (2026-12-18 20:53): the marker's own leave-one-mission-out test, 5 seeds. Not the rule
    training uses: it takes as many top guesses as there are marks (it is told the count), counts a mark found within 2 s
    (hit) / 4 s (others), and its chance is random peaks. Kept here because it is the only held-out reading of all kinds."""
    d = jload(os.path.join(NN, "marker", "check.json"))
    out = {"seeds": d["seeds"], "tolerance_s": d["tolerance_s"], "kinds": {}, "spans": {}}
    names = [m["name"] for m in d["missions"]]
    for kind in POINTS:
        per = {}
        for r in d["rows"]:
            if r["test"] == "other mission" and r["kind"] == kind and "found" in r:
                x = per.setdefault(r["on"], [0.0, 0.0, 0.0])
                x[0] += r["found"]; x[1] += r["of"]; x[2] += r["chance"]
        f, n, c = (sum(x[i] for x in per.values()) for i in range(3))
        keys = [k for k in names if k in per]
        bs = []
        for _ in range(4000):                                # missions resampled (5 clusters: a coarse interval)
            pick = [per[keys[i]] for i in RNG.integers(0, len(keys), len(keys))]
            nn_ = sum(x[1] for x in pick)
            bs.append((sum(x[0] for x in pick) - sum(x[2] for x in pick)) / nn_)
        out["kinds"][kind] = {"marks": int(n / d["seeds"]), "found": round(f / n, 3), "chance": round(c / n, 3),
                              "lift_95_by_mission": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
                              "per_mission": {k: {"found": round(per[k][0] / per[k][1], 3), "chance": round(per[k][2] / per[k][1], 3),
                                                  "marks": int(per[k][1] / d["seeds"])} for k in keys}}
    for kind in SPANS:
        per = {}
        for r in d["rows"]:
            if r["test"] == "other mission" and r["kind"] == kind and "auc" in r:
                per.setdefault(r["on"], []).append(r["auc"])
        out["spans"][kind] = {k: {"auc_mean": round(float(np.mean(v)), 3), "auc_min": round(float(np.min(v)), 3), "auc_max": round(float(np.max(v)), 3)}
                              for k, v in per.items()}
    return out


def training_reports() -> dict:
    """What pass 20 / 21 counted themselves (cache/nn/pass2x_report.json), for scale."""
    out = {}
    for name in ("pass20_report.json", "pass21_report.json"):
        try:
            d = jload(os.path.join(NN, name))
            g, u = (d.get("guess marks") or [{}])[0], (d.get("your marks") or [{}])[0]
            out[name] = {"user": {k: u.get(k) for k in ("marks", "decisions in a marked stretch", "with a mark in reach", "drop marks in / out")},
                         "guesses": {k: g.get(k) for k in ("guess marks", "decisions in a marked stretch", "with a mark in reach", "weight",
                                                           "moves_rewarded", "moves_penalised", "guess penalties clipped")}}
        except (OSError, ValueError):
            pass
    return out


def wilson(k: int, n: int) -> list:
    if not n:
        return [None, None]
    z, p = 1.96, k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(c - h), float(c + h)]


def verdicts(res: dict) -> dict:
    a = res["test_a_v1_guesses_vs_later_user_marks"]
    iv, ck = res["inventory_v2"], res["existing_leave_one_mission_out_check"]
    pb, ph = a["points"]["build"]["vs_all_user_marks"]["bar_mix"], a["points"]["hit"]["vs_all_user_marks"]["bar_mix"]
    fb, fn = a["fate"]["build"], a["fate"]["nothing"]
    ok_n = sum(1 for g in a["nothing"]["guesses"] if g["fate"] == "adopted" or g["share_inside_a_user_no_music_mark"] >= 0.4)
    nm, ns = iv["nothing_used_in_training_in_missions"], iv["nothing_used_in_training_on_the_ship"]
    pct = lambda x: f"{100 * x:.0f}%"
    lift = (pb["precision"] - pb["precision_chance"]) / (1 - pb["precision_chance"])
    return {
        "build": {"verdict": "use with lower weight",
                  "why": f"{a['points']['build']['vs_all_user_marks']['guesses']} guesses a marker made on 3 missions before the user marked them: "
                         f"{pct(pb['precision'])} have a user build within +/- 1 bar (95% {pct(pb['precision_95'][0])}-{pct(pb['precision_95'][1])}; "
                         f"chance {pct(pb['precision_chance'])}, p {pb['precision_p']:.4f}); recall {pct(pb['recall'])} (chance {pct(pb['recall_chance'])}). "
                         f"The user deleted {fb['dismissed']} of {fb['n']}. Weight = precision: about {pb['precision']:.2f} of a user mark "
                         f"({lift:.2f} after chance); today's 0.3 fits, do not raise it.",
                  "weight": round(float(lift), 2)},
        "nothing": {"verdict": "use with lower weight, at the mission start only (plan B1b); mid-mission: cannot tell yet",
                    "why": f"of {fn['n']} guessed stretches the user kept or covered {ok_n} and deleted {fn['dismissed']} "
                           f"(95% for kept: {pct(wilson(ok_n, fn['n'])[0])}-{pct(wilson(ok_n, fn['n'])[1])}); all deleted ones lie in the last 40 s "
                           f"of a mission, both at a mission start were kept. Of the {iv['nothing_used_in_training']['stretches']} used in training, "
                           f"{ns['stretches']} ({ns['seconds']:.0f} s) are on the ship and {nm['stretches']} ({nm['seconds']:.0f} s) in missions; "
                           f"B1b keeps {nm['b1b_survivors']} ({nm['b1b_seconds']:.0f} s; {nm['b1b_seconds_cut_at_arrival']:.0f} s cut where 8+ arrive).",
                    "weight": 0.3},
        "hit": {"verdict": "drop",
                "why": f"{a['points']['hit']['vs_all_user_marks']['guesses']} guesses: {pct(ph['precision'])} within +/- 1 bar of a user hit "
                       f"(chance {pct(ph['precision_chance'])}, p {ph['precision_p']:.2f}); recall {pct(ph['recall'])} of "
                       f"{a['points']['hit']['vs_all_user_marks']['user_marks']} hit marks. Held-out check: found {pct(ck['kinds']['hit']['found'])} "
                       f"vs chance {pct(ck['kinds']['hit']['chance'])}. Already left out of training (CONDUCTOR_ROUGH_KINDS); keep it out."},
        "drop": {"verdict": "cannot tell",
                 "why": "the marker makes no drop guesses (marker.ROUGH_KINDS = build, hit, nothing), in or out. Held-out check (told the "
                        f"count, +/- 4 s): found {pct(ck['kinds']['drop']['found'])} vs chance {pct(ck['kinds']['drop']['chance'])}: worth the "
                        "leave-one-mission-out test. Drop out has 4-5 user marks in all: too few to test."},
        "calm": {"verdict": "cannot tell",
                 "why": "no calm guesses are made. Held-out check (told the count, +/- 4 s): found "
                        f"{pct(ck['kinds']['calm']['found'])} vs chance {pct(ck['kinds']['calm']['chance'])}: worth the leave-one-mission-out test."},
        "song": {"verdict": "cannot tell",
                 "why": f"no song guesses are made; {ck['kinds']['song']['marks']} user marks; held-out check found "
                        f"{pct(ck['kinds']['song']['found'])} vs chance {pct(ck['kinds']['song']['chance'])}."},
        "keep": {"verdict": "drop",
                 "why": "no keep guesses are made; 3 user marks; held-out stretch AUC "
                        + ", ".join(f"{v['auc_mean']:.2f}" for v in ck["spans"]["keep"].values()) + " (0.5 = chance)."}}


def main() -> None:
    tel = jload(os.path.join(NN, "guess1219_telemetry.json"))
    um, gs, B = user_marks(), guesses(), bars()
    # the guess ids hold the grid step: t = mission start + i / 2. Check the mission spans read here are the marker's.
    bad = n = 0
    for (rec, mi), g in gs.items():
        z = tel.get(rec)
        for x in g["marks"]:
            n += 1
            i = int("".join(ch for ch in x["id"][2:] if ch.isdigit()))
            if not z or mi >= len(z["missions"]) or abs(z["missions"][mi][0] + i / HZ - x["t"]) > 0.26:
                bad += 1
    res = {"made": "2026-12-19", "script": "cache/nn/guess1219_measure.py",
           "mission_span_check": {"guesses": n, "not_on_the_grid_of_the_span_read_here": bad},
           "provenance": provenance(um, gs),
           "test_a_v1_guesses_vs_later_user_marks": test_a(um, gs, tel, B),
           "density": density(um, gs, tel),
           "inventory_v2": inventory(um, gs, tel),
           "existing_leave_one_mission_out_check": existing_check()}
    res["training_reports_say"] = training_reports()
    res["verdicts"] = verdicts(res)
    json.dump(rnd(res, 4), open(OUT, "w", encoding="utf-8"), indent=1)
    print("wrote", OUT)
    for k, v in res["verdicts"].items():
        print(f"{k:9s} {v['verdict']}: {v['why']}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
