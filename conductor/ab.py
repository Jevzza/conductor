"""The user's A/B trainer ratings, read for training (2026-12-20: the nightly A/B loop, the set makers and the taste-model
training that lived here are gone with the old director).

What is left: reading review/ab/answers.json (stale / noisy / faulty answers, the pairs a four-way answer gives), the
frozen taste model's scores (the StateDirector replay of old missions and the trainer clip maker still rank joins with
it), the generated blend recipes (_gen_sample) and the training library. Files: review/ab/answers.json, cache/taste_model.pkl.
"""
from __future__ import annotations

import json
import os
import pickle

import numpy as np


HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AB = os.path.join(HERE, "review", "ab")
TASTE = os.path.join(HERE, "cache", "taste_model.pkl")
SR = 44100
PRE, POST = 4.0, 6.0
STATE_NAME = {"explore": "Calm", "tier1": "Fight", "tier2": "Horde", "tier3": "Boss"}
UP_ORDER = {"explore": 0, "bridge": 0, "build": 1, "skirmish": 2, "horde": 3, "peak": 4}


# ── taste model (your judgements) ───────────────────────────────────────────
_RANK = {"calm": 0, "build": 1, "fight": 2, "horde": 3, "boss": 4}
USE_DIR = os.environ.get("CONDUCTOR_TASTE_DIR", "0") == "1"    # tested 2026-11-23: no gain for the trees (62-65% either way)


from .song_roles import direction  # noqa: E402,F401  (moved there 2026-12-20)


def _ctx_dir(ctx) -> str | None:
    try:
        a, b = [s.strip() for s in str(ctx).split("→")]
        return direction(a, b)
    except ValueError:
        return None


USE_PLAN = True


def _feat(lib_by, j) -> dict:
    from . import routes
    f = routes.features(lib_by, j)
    if USE_DIR:          # 2026-11-23: the game's direction (calm-downs were coin flips without it)
        d = j.get("dir")
        f["dir_up"], f["dir_down"], f["dir_same"] = float(d == "up"), float(d == "down"), float(d == "same")
    if USE_PLAN:         # 2026-11-28: one model decides the move AND the blend recipe (user: "I ideally want one")
        from . import planmodel
        f.update(planmodel.feature_dict(j))
    return f


def labelled(lib) -> list[dict]:
    """Every join you've judged: rated review moments + A/B answers."""
    from .ratedjoins import joins_from_reviews
    from . import routes
    # mission moments judge the WHOLE live system (what it chose, when, how): they count most
    rows = [dict(r, w=2.5) for r in joins_from_reviews(lib)]
    by = {t.title: t for t in lib.tracks}
    for a in _answers():
        p = a["pair"]
        d = _ctx_dir(p.get("context"))
        p = dict(p, a=dict(p["a"], dir=d, _at=a.get("at")), b=dict(p["b"], dir=d, _at=a.get("at")))
        if a["choice"] == "marks_only":
            for h, m in zip(routes.hops(by, p["a"]), a["hops"]["a"] or []):
                if m:
                    rows.append(dict(h, dir=d, good=int(m > 0), w=1.8))
            continue
        for side, ms in (a.get("hops") or {}).items():       # a single change you marked on its own
            for h, m in zip(routes.hops(by, p[side]), ms or []):
                if m:
                    rows.append(dict(h, dir=d, good=int(m > 0), w=1.8))
        if a["choice"] in ("a", "b"):
            win, lose = (p["a"], p["b"]) if a["choice"] == "a" else (p["b"], p["a"])
            kind = "how" if str(p.get("quad", "")).startswith(("h", "g")) else "dest"     # g: generated recipe sets
            rows += [dict(win, good=1, w=2.0, _kind=kind), dict(lose, good=0, w=2.0, _kind=kind)]    # clean labels count double
        elif a["choice"] == "both_bad":
            rows += [dict(p["a"], good=0, w=1.5), dict(p["b"], good=0, w=1.5)]
        elif a["choice"] == "both_good":
            rows += [dict(p["a"], good=1, w=1.5), dict(p["b"], good=1, w=1.5)]
    return rows


HALF_LIFE = None      # days; None = every answer counts the same
AGE_FLOOR = 0.25


def age_weight(at) -> float:
    """2026-11-28 (user): newer answers judged better blends - fade older ones by age, never below AGE_FLOOR."""
    if not HALF_LIFE or not at:
        return 1.0
    import datetime as _dt
    try:
        t = _dt.datetime.fromisoformat(str(at).replace("Z", "+00:00"))
    except ValueError:
        return 1.0
    days = (_dt.datetime.now(_dt.timezone.utc) - t).total_seconds() / 86400
    return max(AGE_FLOOR, 0.5 ** (max(0.0, days) / HALF_LIFE))


def taste_pairs(rows) -> list:
    """(winner row, loser row, weight, group) for the one model. Your head-to-heads (A/B and four-way
    answers, tweaks: they arrive as consecutive winner/loser rows of weight 2.0) plus, from the other
    ratings (mission moments, per-change marks, in-game thumbs), a good and a bad one at the SAME moment."""
    import zlib
    grp = lambda r: zlib.crc32(f"{r['a']}|{round(r['t_out'])}".encode("utf-8"))
    out, k = [], 0
    rest = []
    while k < len(rows):
        r = rows[k]
        if r.get("w") == 2.0 and k + 1 < len(rows) and rows[k + 1].get("w") == 2.0 and r["good"] == 1 and rows[k + 1]["good"] == 0:
            out.append((r, rows[k + 1], 2.0 * age_weight(r.get("_at")), grp(r)))
            k += 2
            continue
        rest.append(r)
        k += 1
    by_g = {}
    for r in rest:
        by_g.setdefault(grp(r), []).append(r)
    for g, rs in by_g.items():
        good, bad = [r for r in rs if r["good"]], [r for r in rs if not r["good"]]
        pairs = [(x, y) for x in good for y in bad][:12]          # a busy moment can't drown the rest
        for x, y in pairs:
            out.append((x, y, min(x.get("w", 1.0), y.get("w", 1.0)) * age_weight(x.get("_at")), g))
    return out


# 2026-12-01: tested with whole songs held out - the newer half of the answers 69.8 %, everything 65.3 %, the older
# half a coin flip. The taste model learns only from answers since then (None = everything).
TRAIN_SINCE = "2026-11-27T01:56"


_TM = None


_TM_MTIME = None
import threading as _threading
_TM_LOCK = _threading.Lock()


def _taste_model():
    """The trained taste model, reloaded whenever a training round rewrites it (live app too)."""
    global _TM, _TM_MTIME
    m = os.path.getmtime(TASTE)
    if _TM is None or m != _TM_MTIME:
        with _TM_LOCK:                      # 2026-11-29: warm-up + planner threads loaded it twice at once
            if _TM is None or m != _TM_MTIME:
                _TM, _TM_MTIME = pickle.load(open(TASTE, "rb")), m
    return _TM


def taste(lib_by, j) -> float:
    return taste_many(lib_by, [j])[0]


def taste_many(lib_by, routes_, dir: str | None = None) -> list[float]:
    """Score many candidate changes in one go (live planning). dir = the game's up/down/same."""
    tm = _taste_model()
    X = []
    for r in routes_:
        f = _feat(lib_by, dict(r, dir=dir) if dir else r)
        f.setdefault("dir_up", 0.0); f.setdefault("dir_down", 0.0); f.setdefault("dir_same", 0.0)
        X.append([f.get(k, 0.0) for k in tm["keys"]])
    if not X:
        return []
    X = np.array(X)
    if not tm.get("pairwise"):
        return tm["model"].predict_proba(X)[:, 1].tolist()
    # 2026-11-28: the model answers "does this one beat that one?" - each candidate's score is how often it
    # wins against all the others (0.5 for a lone candidate)
    n = len(X)
    if n == 1:
        return [0.5]
    D = (X[:, None, :] - X[None, :, :]).reshape(n * n, -1)
    P = tm["model"].predict_proba(D)[:, 1].reshape(n, n)
    np.fill_diagonal(P, 0.0)
    return (P.sum(1) / (n - 1)).tolist()


# ── clips ───────────────────────────────────────────────────────────────────
_AUDIO: dict = {}


# ── pairs ───────────────────────────────────────────────────────────────────
# 2026-11-25: "how" sets rendered before the beat-locked batch (21:10, 24 Nov) were judged on blends with
# known bugs (filter-sweep kick, off-beat drift, volume dips/surges, off-bar drops). Training skips them.
STALE_HOW_BEFORE = 1795575010


def stale(qid: str) -> bool:
    import re as _re
    m = _re.match(r"h(\d+)_", qid or "")
    return bool(m) and int(m.group(1)) < STALE_HOW_BEFORE


def fine_set(a) -> set:
    """Options you'd still be happy with in game (2026-11-24 "✓ Fine" mark; the best always is).
    Older answers have no marks: only the best."""
    if a.get("verdict") is not None:            # 2026-11-28: Good/Bad per option (no forced best)
        return {int(k) for k, v in a["verdict"].items() if v == "good"}
    return set(a.get("fine") or []) | ({a["best"]} if a.get("best") is not None else set())


GRADE = {"good": 2, "close": 1, "bad": 0}     # absolute grades: ship it / almost / wrong idea


def quad_pairs(a) -> list[tuple[int, int]]:
    """(winner, loser) head-to-heads a best/worst/fine answer settles. Your favourite beats every other
    option (a style choice, even over fine ones). The middle ones beat the worst - unless the worst was
    marked fine and they weren't. No worst (all others fine) = only the favourite's wins."""
    if a.get("verdict") is not None:            # 2026-11-28: each option graded on its own; Unsure = left out
        g = {int(k): GRADE[v] for k, v in a["verdict"].items() if v in GRADE}
        return [(x, y) for x in sorted(g) for y in sorted(g) if g[x] > g[y]]
    b, w = a.get("best"), a.get("worst")
    n = len(a["quad"]["options"])
    if b is None or b == w:
        return []
    # 2026-11-28 (user: "it should only ever see one right and one wrong"): only CLEAR head-to-heads, a kept
    # option (best or fine) over a rejected one. Shades (best vs fine, meh vs worst) taught noise: 59% -> 61%
    # on unseen clear pairs. Answers from before the Fine mark: only best over worst is certain.
    if a.get("fine") is None:
        return [(b, w)] if w is not None else []
    keep = fine_set(a)
    return [(x, y) for x in sorted(keep) for y in range(n) if y not in keep]


def _rank(a):
    """clip -> 2 best, 1 middle, 0 worst (None if the answer settles nothing). Verdicts: good 2, unsure 1, bad 0."""
    if a.get("verdict") is not None:
        v = a["verdict"]
        if not any(x in GRADE for x in v.values()):
            return None
        return {c: {"good": 3, "close": 2, "bad": 0}.get(v.get(str(k)), 1) for k, c in enumerate(a["quad"]["clips"])}
    b, w = a.get("best"), a.get("worst")
    if b is None or b == w:
        return None
    return {c: (2 if k == b else 0 if k == w else 1) for k, c in enumerate(a["quad"]["clips"])}


def _answers() -> list[dict]:
    """All answers as A/B pairs. A four-way answer (best + worst of 4 options) becomes the 5
    head-to-heads it settles: best beats each of the other 3, the middle 2 each beat the worst."""
    p = os.path.join(AB, "answers.json")
    raw = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else []
    out = []
    nz = noisy()
    regraded = {a["quad"]["repeat_of"] for a in raw if a.get("kind") == "quad" and a["quad"].get("regrade")
                and a.get("verdict") is not None and _rank(a) is not None}
    for a in raw:
        if a.get("kind") == "moment":           # 2026-12-01: "does this response fit this game moment" - not a blend rating
            continue
        if a.get("kind") != "quad":
            out.append(a)
            continue
        if a["quad"]["id"] in regraded:         # 2026-11-28: you graded this set again - the new answer replaces it
            continue
        if a["quad"].get("repeat_of") and not a["quad"].get("regrade"):   # blind repeats: consistency() only
            continue
        if stale(a["quad"]["id"]):
            continue
        q = a["quad"]
        from . import planmodel as _pm
        stored = q.get("plans") or [None] * len(q["options"])
        flt = faulty().get(q["id"], set())
        opts = [dict(o, _plan=_pm.graded(a, k) or (stored[k] if k < len(stored) else None), _pctx=_pm._ctx(q, o))
                for k, o in enumerate(q["options"])]
        mk = lambda i, j, ch, hops=None: {"pair": {"id": f"{q['id']}_{i}{j}", "context": q["context"], "a": opts[i], "b": opts[j],
                                                   "model_pick": ("a" if q.get("model_pick") == i else "b" if q.get("model_pick") == j else None),
                                                   "quad": q["id"]},
                                          "choice": ch, "hops": hops or {}, "at": a.get("at")}
        best, worst = a.get("best"), a.get("worst")
        if a.get("verdict") is not None:       # absolute verdicts: Good beats Bad; all-Bad / all-Good stand alone
            tp = training_pairs(a, nz)
            out += [mk(x, y, "a") for x, y in tp]
            if not tp:                         # one grade only: all Good / all Bad stand alone (all Close: nothing)
                gr = {int(k_): v for k_, v in a["verdict"].items() if v in GRADE and int(k_) not in flt}
                good, bad = sorted(k_ for k_, v in gr.items() if v == "good"), sorted(k_ for k_, v in gr.items() if v == "bad")
                if len(set(gr.values())) > 1:        # mixed grades but no usable comparison (noisy set): nothing certain
                    good = bad = []
                same, ch = (good, "both_good") if good else (bad, "both_bad")
                out += [mk(same[i], same[min(i + 1, len(same) - 1)], ch) for i in range(0, len(same), 2)]
        elif a.get("all") in ("bad", "good"):
            ch = "both_bad" if a["all"] == "bad" else "both_good"
            out += [mk(0, 1, ch), mk(2, 3, ch)]
        elif best is not None and best != worst:
            fine = fine_set(a)
            for x, y in training_pairs(a, nz):
                p = mk(x, y, "a")
                if a.get("fine") is not None:
                    p["fine"] = {"a": x in fine, "b": y in fine}
                out.append(p)
        for k, e in (a.get("edits") or {}).items():      # your Tweak beats the option as it was
            k = int(k)
            if k in flt:
                continue
            tp = _pm.tweak_pair(a, k)
            if tp:
                out.append({"pair": {"id": f"{q['id']}_tw{k}", "context": q["context"], "a": dict(opts[k], _plan=tp[0]),
                                     "b": dict(opts[k], _plan=tp[1]), "model_pick": None, "quad": q["id"]},
                            "choice": "a", "hops": {}, "at": a.get("at")})
        for k, ms in (a.get("hops") or {}).items():      # per-change marks, once per option
            if any(ms or []):
                k = int(k)
                out.append(mk(k, k, "marks_only", {"a": ms}))
    return out


NOISY = os.path.join(HERE, "cache", "live", "noisy_sets.json")


FAULTY = os.path.join(AB, "faulty.json")     # {set id: options}: judged with a fault the AI can't see (2026-11-30)
USE_FAULTY = False                            # audit only: train with them in, to compare


def faulty() -> dict:
    if USE_FAULTY:
        return {}
    try:
        return {q: set(v["options"]) for q, v in json.load(open(FAULTY, encoding="utf-8")).items()}
    except (OSError, ValueError):
        return {}


def training_pairs(a, nz) -> list[tuple[int, int]]:
    """_training_pairs minus the comparisons that touch a faulty option."""
    bad = faulty().get(a["quad"]["id"], ())
    return [p for p in _training_pairs(a, nz) if p[0] not in bad and p[1] not in bad]


def _training_pairs(a, nz) -> list[tuple[int, int]]:
    """(winner, loser) head-to-heads one first answer contributes, after the noisy marks: dropped bad
    questions and ties, doubled confirmations, and majority verdicts from tie-breaker repeats."""
    qid = a["quad"]["id"]
    out = []
    for x, y in quad_pairs(a):
        if not skip_pair(nz, qid, x, y):
            out += [(x, y)] * (2 if confirmed(nz, qid, x, y) else 1)
    e = nz.get(qid) or {}
    if not e.get("quiet"):
        out += [tuple(p) for p in e.get("resolved", []) if sorted(p) not in e.get("twins", [])]
    return out


def noisy() -> dict:
    try:
        return json.load(open(NOISY, encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def skip_pair(nz: dict, qid, i: int, j: int) -> bool:
    e = nz.get(qid)
    if not e:
        return False
    lo, hi = min(i, j), max(i, j)
    return bool(e["quiet"] or [lo, hi] in e["twins"]
                or any(c[0] == lo and c[1] == hi for c in e.get("contra", [])))


def confirmed(nz: dict, qid, w: int, l: int) -> bool:
    """You picked w over l in the original AND the blind repeat: count it twice."""
    e = nz.get(qid)
    return bool(e and [w, l] in e.get("confirmed", []))


# fill1 dropped (won 2/13); 2026-11-24 layered blends added (user: the lead-ins still ended in a bang)
HOW_STYLES = ("swap8", "swap8d", "swap4", "swap4d", "layer4", "layer8")
HOW_ALWAYS = ("swap8", "swap8d")               # the user's drop swap (both versions) + 1 more vs the quick blend


def _gen_sample(rng, tm: bool, bars: int | None = None) -> str:
    """One random blend plan: routes.gen_sample (moved there 2026-12-20)."""
    from . import routes
    return routes.gen_sample(rng, tm, bars)


FALLBACK_RATINGS = 12          # bridge sets carry the fixed fallback blend until you've rated it this often


REPEATS_PER_SET = 3     # 2026-11-23: blind re-asks of answered sets, so we know how consistent the target itself is


from .train_libs import training_library  # noqa: E402,F401  (moved there 2026-12-20)


