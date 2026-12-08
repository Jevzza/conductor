"""Self-scoring tuner for the in-game reactions (2026-12-06).

User: "is there any sort of automated testing ... like reinforcement learning, where it teaches itself?" The reward
models (taste/critic) are too weak to optimise against, so this uses VERIFIABLE scores computed straight from the
telemetry and the rendered audio - the same complaints the ratings carry:

  mismatch   how far the music's energy sits from what the crowd calls for (0 = always right)       ("wrong energy")
  late       seconds until the music answers a big crowd rise                                          ("late")
  clunk      level jump + spectral spike at each join, beyond what the song itself does               ("clunky")
  horde_calm share of the time it is calm (bottom third of the song) with 15+ enemies within 20 m     ("calm mid-horde")

  python -m conductor.tune validate          do the scores agree with the ratings you already gave? (run this first)
  python -m conductor.tune search [minutes]  replay every recorded mission, try settings for moments.LEARN, keep the best
  python -m conductor.tune nightly [minutes] search, but only if the game isn't running (waits for it to close)

Results: cache/tune/runs.jsonl (every config), cache/tune/report.json (best vs the current settings), and
models/learn_tuned_candidate.json - NOT applied automatically (models/learn_tuned.json is what moments reads).
"""
from __future__ import annotations

import glob
import json
import os
import pickle
import random
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "cache", "tune")
PLAYLISTS = ("Darktide", "Darktide II", "Video Games")


def _low_priority():
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    try:
        import psutil
        import threadpoolctl
        threadpoolctl.threadpool_limits(2)
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception:
        pass


def _game_running() -> bool:
    try:
        import psutil
        return any((p.info["name"] or "").lower() == "darktide.exe" for p in psutil.process_iter(["name"]))
    except Exception:
        return False


# ── scores ───────────────────────────────────────────────────────────────────
_DIST: dict = {}


def _rms_db(y, sr, step):
    h = int(step * sr)
    n = len(y) // h
    if n == 0:
        return np.zeros(0)
    m = y[:n * h].reshape(n, h, -1)
    return 20 * np.log10(np.sqrt((m ** 2).mean(axis=(1, 2))) + 1e-9)


def _song_dist(A, sr, step):
    """The song's own loudness distribution (per step), so 'energy' means 'where in THIS song'."""
    if A.title not in _DIST:
        from . import routes
        _DIST[A.title] = np.sort(_rms_db(routes._audio(A), sr, step))
    return _DIST[A.title]


def _flux(y, sr, hop):
    mono = y.mean(axis=1) if y.ndim > 1 else y
    n = 1024
    if len(mono) < n + hop:
        return np.zeros(0)
    fr = np.lib.stride_tricks.sliding_window_view(mono, n)[::hop] * np.hanning(n)
    mag = np.abs(np.fft.rfft(fr, axis=1))
    return np.maximum(0, np.diff(np.log1p(mag), axis=0)).sum(axis=1)


def target(rows, i):
    """What the crowd calls for (0..1) over the clip, at STEP - the actual crowd, no look-ahead."""
    from .moments import _crowd_curve
    c, pk = _crowd_curve(rows, i)
    tq = np.maximum(np.clip((c / np.maximum(pk, 8.0) - 0.15) / 0.75, 0, 1), np.clip((c - 5) / 25, 0, 1))
    return c, tq


def scores(y, sr, A, rows, i, seams) -> dict:
    from .moments import PRE_S, STEP
    c, tq = target(rows, i)
    dist = _song_dist(A, sr, STEP)
    db = _rms_db(y, sr, STEP)
    n = min(len(db), len(tq))
    db, tq, c = db[:n], tq[:n], c[:n]
    m = np.searchsorted(dist, db) / max(1, len(dist))
    m = np.convolve(m, np.ones(5) / 5, mode="same")             # ~1 s: energy, not single hits
    k0 = int(PRE_S / STEP) + 2
    reg = slice(k0, n)
    mismatch = float(np.mean(np.abs(m[reg] - tq[reg]))) if n > k0 else 0.0
    # late: for each big crowd rise after the moment, how long until the music has come half the way up
    lates = []
    k = k0
    while k < n - 5:
        if tq[k] - tq[max(0, k - 15)] >= 0.3 and m[k] < tq[k] - 0.15:
            need = m[k] + 0.5 * (tq[k] - m[k])
            j = next((j for j in range(k, n) if m[j] >= need), None)
            lates.append(((j if j is not None else n + 25) - k) * STEP)   # never answered: counted as 5 s past the end
            k += 25
        else:
            k += 1
    late = float(np.mean(lates)) if lates else None
    # clunk at each join: level jump and spectral spike, relative to the clip's own typical spike
    hop = int(0.02 * sr)
    fl = _flux(y, sr, hop)
    med = float(np.median(fl)) + 1e-9 if len(fl) else 1.0
    cl = []
    for s in seams or []:
        if not (PRE_S + 0.3 <= s <= len(y) / sr - 0.7):
            continue
        a0, a1 = int((s - 0.6) * sr), int(s * sr)
        b1 = int((s + 0.6) * sr)
        jump = abs(20 * np.log10(np.sqrt((y[a0:a1] ** 2).mean()) + 1e-9) - 20 * np.log10(np.sqrt((y[a1:b1] ** 2).mean()) + 1e-9))
        f0, f1 = int((s - 0.15) * sr / hop), int((s + 0.15) * sr / hop)
        spike = float(fl[max(0, f0):max(f0 + 1, f1)].max() / med) if len(fl) else 0.0
        cl.append(min(jump, 12) / 6 + max(0.0, spike - 3) / 4)
    clunk = float(np.mean(cl)) if cl else 0.0
    hc = (c[reg] >= 15) & (m[reg] < 0.33)
    return {"mismatch": round(mismatch, 4), "late": None if late is None else round(late, 2), "n_rises": len(lates),
            "clunk": round(clunk, 3), "joins": len(cl), "horde_calm": round(float(hc.mean()) if n > k0 else 0.0, 3),
            "react": round(float(np.std(m[reg])) if n > k0 else 0.0, 3)}


def reward(s: dict) -> float:
    """One number, lower = better. 2026-12-06 validate on 90 rated clips: the tags agree with react (AUC 0.75),
    late (0.63) and mismatch (0.61); my clunk score did NOT (0.55) so it is left out; calm-mid-horde is the user's
    hard rule. None of them predicts the overall Good/Bad verdict (CV AUC ~0.48) - this fixes named complaints,
    the ratings still judge the result."""
    return (s["mismatch"] + 0.04 * (s["late"] if s["late"] is not None else 0.0) - 0.5 * s["react"]
            + 1.0 * s["horde_calm"])


# ── data: every recorded mission, replayed once (cached) ─────────────────────
def _libs():
    from .library import Library
    from .playlists import all_playlists
    pls = all_playlists()
    out = {}
    for name in PLAYLISTS:
        if name in pls:
            lib = Library.build(pls[name], os.path.join(HERE, "cache"), progress=lambda m: None, backfill=False, cached_only=True)
            out[name] = (lib, {t.title: t for t in lib.tracks})
    return out


def _missions(libs):
    """[(recording, rows)] for every mission with enemy telemetry, replayed with the current director (cached by file)."""
    from . import moments as M
    from .profile import Profile
    os.makedirs(OUT, exist_ok=True)
    prof = Profile.load(os.path.join(HERE, "profiles", "darktide.json"))
    lib = next(iter(libs.values()))[0]
    arr_m = os.path.getmtime(os.path.join(HERE, "models", "arrival.joblib")) if os.path.exists(os.path.join(HERE, "models", "arrival.joblib")) else 0
    seen, out = set(), []
    for f in sorted(glob.glob(os.path.join(HERE, "recordings", "darktide_*.jsonl"))):
        sz = os.path.getsize(f)
        if sz in seen:                     # the same session archived twice (byte-identical)
            continue
        seen.add(sz)
        cp = os.path.join(OUT, os.path.basename(f) + ".rows.pkl")
        key = (os.path.getmtime(f), arr_m)
        if os.path.exists(cp):
            try:
                k_, rs = pickle.load(open(cp, "rb"))
                if k_ == key:
                    out += [(os.path.basename(f), r) for r in rs]
                    continue
            except Exception:
                pass
        ev = M._events(f)
        if not any(e.kind == "param" and e.data.get("name") == "foe_20" for _, e in ev[:20000]):
            continue
        rs = []
        for span in M._missions(ev):
            print(f"replaying {os.path.basename(f)} {span[0]:.0f}-{span[1]:.0f}", flush=True)
            rows = M.replay(f, span, lib, prof)[0]
            rs.append([{k: r.get(k) for k in ("t", "foe20", "foe10", "near", "arr", "kills", "elite", "elite_breed",
                                               "down", "hp", "tough", "abil")} for r in rows])
        pickle.dump((key, rs), open(cp, "wb"))
        out += [(os.path.basename(f), r) for r in rs]
    return out


def _windows(missions, n, rng):
    """Moments worth reacting to: the crowd changes a lot inside the 30 s (both ways), from every mission."""
    from .moments import PRE_S, POST_S, STEP
    a, b = int(PRE_S / STEP), int(POST_S / STEP)
    pool = []
    for name, rows in missions:
        for i in range(a + 1, len(rows) - b - 1, int(10 / STEP)):
            c = [r["foe20"] or 0 for r in rows[i - a:i + b]]
            if max(c) >= 8 and max(c) - min(c) >= 6:
                pool.append((name, rows, i))
    rng.shuffle(pool)
    return pool[:n]


def _jobs(libs, wins, rng):
    """Each window gets a fixed random song + position, so every config is judged on exactly the same music."""
    jobs = []
    names = list(libs)
    for w in wins:
        pl = rng.choice(names)
        by = libs[pl][1]
        A = rng.choice([t for t in libs[pl][0].tracks if not getattr(t, "chill", False) and t.duration > 120])
        jobs.append((w, pl, A.title, rng.uniform(30, A.duration - 60), rng.randrange(1 << 30)))
    return jobs


def evaluate(libs, jobs, P) -> list:
    from . import moments as M
    from . import routes
    sr = routes.SR
    out = []
    for (name, rows, i), pl, title, posT, seed in jobs:
        by = libs[pl][1]
        A = by[title]
        try:
            res = M._learned(by, A, posT, rows, i, sr, random.Random(seed), P=P)
        except Exception as e:
            res = None
            print("   render failed:", repr(e)[:120], flush=True)
        if res is None:
            y = routes._take(routes._audio(A), posT - M.PRE_S, M.PRE_S + M.POST_S)
            seams = []
        else:
            y, marks, lanes, route, names = res
            seams = sorted({l["t0"] for l in lanes} | set(marks))
        s = scores(y, sr, A, rows, i, seams)
        s["reward"] = round(reward(s), 4)
        out.append(s)
    return out


def _summ(rs):
    late = [r["late"] for r in rs if r["late"] is not None]
    return {"reward": round(float(np.mean([r["reward"] for r in rs])), 4),
            "mismatch": round(float(np.mean([r["mismatch"] for r in rs])), 4),
            "late_s": round(float(np.mean(late)), 2) if late else None,
            "clunk": round(float(np.mean([r["clunk"] for r in rs])), 3),
            "horde_calm": round(float(np.mean([r["horde_calm"] for r in rs])), 3),
            "joins_per_clip": round(float(np.mean([r["joins"] for r in rs])), 2)}


SPACE = {"thresh": (0.15, 0.45), "gap_bars": (1, 6), "far_bars": (4, 16), "ahead_s": (0.0, 12.0), "trend_cap": (5.0, 30.0),
         "arr_p": (0.6, 0.95), "arr_q": (0.4, 0.9), "margin": (0.0, 0.25), "floor_lo": (2.0, 10.0),
         "floor_span": (10.0, 40.0), "horde_n": (8.0, 25.0)}
INTS = {"gap_bars", "far_bars"}


def _sample(rng, base=None, scale=1.0):
    P = {}
    for k, (lo, hi) in SPACE.items():
        if base is None:
            v = rng.uniform(lo, hi)
        else:
            v = base[k] + rng.gauss(0, 0.25 * scale * (hi - lo))
        v = min(hi, max(lo, v))
        P[k] = int(round(v)) if k in INTS else round(v, 3)
    return P


def search(minutes: float = 60.0, n_windows: int = 60, seed: int | None = None, n_hold: int = 40) -> dict:
    """Random + local search on moments.LEARN, scored on the same windows each time, for `minutes`."""
    _low_priority()
    from . import moments as M
    t_end = time.time() + 60 * minutes
    rng = random.Random(seed if seed is not None else int(time.time()))
    libs = _libs()
    missions = _missions(libs)
    # 2026-12-07: the first 1-hour run (24 windows) "won" by 9 % and then LOST on 24 fresh windows (2 better, 7 worse):
    # it learned those windows, not the music. Now more windows to search on, and a held-out set it never sees that
    # decides whether the winner is real.
    allw = _windows(missions, n_windows + n_hold, rng)
    wins, hold = allw[:n_windows], allw[n_windows:]
    jobs = _jobs(libs, wins, rng)
    hjobs = _jobs(libs, hold, rng)
    print(f"{len(missions)} missions, {len(jobs)} windows; searching for {minutes:.0f} min", flush=True)
    os.makedirs(OUT, exist_ok=True)
    log = open(os.path.join(OUT, "runs.jsonl"), "a", encoding="utf-8")
    base_P = dict(M.LEARN)
    t0 = time.time()
    base = evaluate(libs, jobs, base_P)
    per = time.time() - t0
    best = (np.mean([r["reward"] for r in base]), base_P, base)
    log.write(json.dumps({"t": time.time(), "P": base_P, "baseline": True, **_summ(base)}) + "\n"); log.flush()
    print(f"baseline {_summ(base)}  ({per:.0f} s per config)", flush=True)
    n = 0
    while time.time() + per * (1 + 2 * len(hjobs) / max(1, len(jobs))) < t_end:
        if _game_running():                       # user rule: no background jobs while playing
            print("game running - paused", flush=True)
            while _game_running():
                time.sleep(60)
        n += 1
        P = _sample(rng) if n % 3 == 1 else _sample(rng, best[1], scale=0.5 if n < 20 else 0.25)
        rs = evaluate(libs, jobs, P)
        r = float(np.mean([x["reward"] for x in rs]))
        log.write(json.dumps({"t": time.time(), "P": P, **_summ(rs)}) + "\n"); log.flush()
        if r < best[0]:
            best = (r, P, rs)
            print(f"[{n}] new best {_summ(rs)}", flush=True)
    # is the winner really better? judged ONLY on the held-out windows (paired bootstrap)
    hb, hw = evaluate(libs, hjobs, base_P), evaluate(libs, hjobs, best[1])
    d = np.array([b["reward"] - w["reward"] for b, w in zip(hb, hw)])
    bs = [float(np.mean(rng.choices(list(d), k=len(d)))) for _ in range(2000)] if len(d) else [0.0]
    rep = {"when": time.strftime("%Y-%m-%d %H:%M"), "configs_tried": n + 1, "windows": len(jobs),
           "search_current": _summ(base), "search_best": _summ(best[2]),
           "current": _summ(hb), "best": _summ(hw), "best_params": best[1], "current_params": base_P, "held_out_windows": len(hjobs),
           "windows_better": int((d > 0).sum()), "windows_worse": int((d < 0).sum()),
           "chance_really_better": round(float(np.mean(np.array(bs) > 0)), 3)}
    json.dump(rep, open(os.path.join(OUT, "report.json"), "w", encoding="utf-8"), indent=1)
    json.dump(rep, open(os.path.join(OUT, time.strftime("report_%Y%m%d_%H%M.json")), "w", encoding="utf-8"), indent=1)
    rep["verdict"] = ("worth a listen: better on held-out windows" if rep["chance_really_better"] >= 0.9 and
                      rep["windows_better"] > rep["windows_worse"] else "not real: no better on held-out windows")
    if rep["verdict"].startswith("worth"):      # only a held-out winner becomes a candidate (still not applied)
        json.dump({"params": best[1], "report": rep}, open(os.path.join(HERE, "models", "learn_tuned_candidate.json"), "w",
                                                             encoding="utf-8"), indent=1)
    return rep


# ── do the scores agree with the ratings? ────────────────────────────────────
def _decode(path, sr):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "2", "-ar", str(sr), "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2)


def validate() -> dict:
    """Score every rated 30 s window clip and check the scores against your verdicts and tags."""
    _low_priority()
    from . import moments as M
    from . import routes
    from sklearn.metrics import roc_auc_score
    sr = routes.SR
    libs = _libs()
    by_all = {}
    for _, (lib, by) in libs.items():
        by_all.update(by)
    missions = _missions(libs)
    ans = [a for a in json.load(open(os.path.join(HERE, "review", "ab", "answers.json"), encoding="utf-8"))
           if a.get("kind") == "moment" and (a.get("moment") or {}).get("moment_kind") == "window"]
    recs = []
    for a in ans:
        m = a["moment"]
        A = by_all.get(m.get("song"))
        hit = [(rows, min(range(len(rows)), key=lambda j: abs(rows[j]["t"] - m["game_t"])))
               for name, rows in missions if name == m.get("src") and rows and rows[0]["t"] <= m["game_t"] <= rows[-1]["t"]]
        if A is None or not hit:
            continue
        rows, i = hit[0]
        for k, clip in enumerate(m["clips"]):
            v = (a.get("verdict") or {}).get(str(k))
            if v is None:
                continue
            p = os.path.join(HERE, "review", clip)
            if not os.path.exists(p):
                continue
            y = _decode(p, sr)
            seams = [x["t0"] for x in (m.get("layers") or [[]] * len(m["clips"]))[k]] + list((m.get("seams") or [[]] * 9)[k][1:])
            s = scores(y, sr, A, rows, i, seams)
            s["reward"] = reward(s)
            recs.append((v, set((a.get("tags") or {}).get(str(k), [])), s))
    out = {"clips": len(recs)}

    def auc(pos, neg, key):
        xs = [(1, s[key]) for v, t, s in recs if pos(v, t) and s[key] is not None] + \
             [(0, s[key]) for v, t, s in recs if neg(v, t) and s[key] is not None]
        if len({c for c, _ in xs}) < 2:
            return None
        return {"auc": round(float(roc_auc_score([c for c, _ in xs], [x for _, x in xs])), 2),
                "n": f"{sum(c for c, _ in xs)} vs {sum(1 - c for c, _ in xs)}"}
    # AUC > 0.5: the score is higher on the clips you called worse - i.e. it agrees with you
    out["reward vs Bad (not Good/Close)"] = auc(lambda v, t: v == "bad", lambda v, t: v in ("good", "close"), "reward")
    out["late vs 'late' tag"] = auc(lambda v, t: "late / missed the action" in t, lambda v, t: "hits with the action" in t
                                    or v == "good", "late")
    out["clunk vs 'clunky' tag"] = auc(lambda v, t: "clunky transition" in t, lambda v, t: "seamless" in t
                                       or "feels natural" in t, "clunk")
    out["mismatch vs 'wrong energy'"] = auc(lambda v, t: "wrong energy" in t, lambda v, t: "right energy" in t, "mismatch")
    out["react vs 'clearly reacts' tag"] = auc(lambda v, t: "clearly reacts" in t,
                                                             lambda v, t: "can't hear it react" in t, "react")
    out["horde_calm vs Bad"] = auc(lambda v, t: v == "bad", lambda v, t: v in ("good", "close"), "horde_calm")
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "validate.json"), "w", encoding="utf-8"), indent=1)
    pickle.dump(recs, open(os.path.join(OUT, "validate_recs.pkl"), "wb"))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "validate"
    if cmd == "validate":
        print(json.dumps(validate(), indent=1))
    elif cmd in ("search", "nightly"):
        mins = float(sys.argv[2]) if len(sys.argv) > 2 else 60.0
        if cmd == "nightly":
            while _game_running():
                time.sleep(120)
        nw = int(sys.argv[3]) if len(sys.argv) > 3 else 60
        nh = int(sys.argv[4]) if len(sys.argv) > 4 else 40
        print(json.dumps(search(mins, n_windows=nw, n_hold=nh), indent=1))
