"""The user's mission marks as a training reward (2026-12-17).

The user marks, on mission footage, the instant the music should do something (review/mark.html, nn/marks.py).
Here each mark becomes wins and losses on the net's own move list, at the decisions of that mission:

  a move of the marked kind that arrives at the mark            wins   (closer = more)
  a move of that kind arriving somewhere else in the marked
  stretch ("here, not 3 s earlier or later")                    loses
  doing nothing when a marked move could have been made now     loses
  "no music" stretch: going silent wins, playing on loses; "leave it" stretch: keep wins, any move loses
  2026-12-18 user: "No music means no music." Going silent wins only as much of the stretch as it stays silent for;
  a music-out move that comes back early earns only its share (the next decision can go silent again).

Nothing here runs in the game: the net learns to do this by itself. Only the stretch the user actually marked is
judged (first mark - PAD to last mark + PAD); the rest of the mission is left to the other teachers.
The last TEST share of every marked mission's marks is never trained on: nn/mark_check.py counts on those whether a
net answers marks it has not seen.

Old recordings hold no kills by enemy type (only a 5 s count). A "hit" mark on one of them stands in for the kill it
was made on: `standins()` gives the missing game event, flagged, so the net sees a cause for the hit.
"""
from __future__ import annotations

import os

import numpy as np

from . import state_in as SI
from .marks import load_marks

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ON = os.environ.get("CONDUCTOR_MARKS", "0") == "1"
W_MARK = float(os.environ.get("CONDUCTOR_W_MARK", "3.0"))       # a move that does the mark, on the mark
W_MISS = float(os.environ.get("CONDUCTOR_W_MARK_MISS", "1.5"))  # the marked kind of move, in the wrong place
W_SKIP = float(os.environ.get("CONDUCTOR_W_MARK_SKIP", "2.0"))  # nothing done although the mark could be met now
TEST = float(os.environ.get("CONDUCTOR_MARKS_TEST", "0.3"))     # share of each mission's marks (the last ones) kept unseen
PAD = 5.0
# 2026-12-18 user: after a "no music" stretch the music must not fade in over a bar straight into the middle of a song.
# It comes back as a song starting afresh (its introduction or a build-up), faded in slowly. Training only, opt-in:
#   a song change arriving at the stretch's end (-1 .. +COMEBACK_S) onto a calm part / build-up over 4+ bars   wins W_BACK
#   ... onto an intense part, or a quick (< 2 bars) one                                                     loses W_BACK / 2
#   the same song's parts brought back there (the music-out move's own return, or any in-song move)           loses W_BACK / 2
COMEBACK = os.environ.get("CONDUCTOR_MARK_COMEBACK", "0") == "1"
W_BACK = float(os.environ.get("CONDUCTOR_W_MARK_BACK", "3.0"))
COMEBACK_S = 8.0
TOL = {"hit": 0.9, "drop": 2.0, "calm": 2.0, "build": 2.0, "song": 2.0}    # s; this footage's clock is only good to ~0.5 s
POINT = tuple(TOL)
# what a hit mark with no reason stands for; with a reason (page: special / monster / elite killed, blast or ability)
# the stand-in says that instead
REASON_KIND = {"special killed": "special", "monster killed": "monster", "elite killed": "elite"}


def _same_file(a: str, b: str) -> bool:
    try:
        return os.path.getsize(a) == os.path.getsize(b)
    except OSError:
        return False


def _rec_path(name: str) -> str:
    return os.path.join(HERE, "recordings", name if name.endswith(".jsonl") else name + ".jsonl")


def by_recording(names=None) -> dict:
    """{recording file name as training knows it: [marks]}. A marked recording that is a byte-for-byte copy of another
    (same size) is matched to the name in `names`."""
    out = {}
    for m in load_marks():
        if m["kind"] == "wrong":
            continue
        rec = m["recording"] + ".jsonl"
        if names is not None and rec not in names:
            rec = next((n for n in names if _same_file(_rec_path(n), _rec_path(rec))), rec)
        out.setdefault(rec, []).append(m)
    for v in out.values():
        v.sort(key=lambda m: m["t"])
    return out


def stretches(marks: list) -> list:
    """[(mission, t0, t1, t_split)] of one recording: what was marked, and from where on the marks are kept unseen."""
    out = []
    for mi in sorted({m["mission"] for m in marks}):
        ms = [m for m in marks if m["mission"] == mi]
        t0 = ms[0]["t"] - PAD
        t1 = max(float(m.get("t_end") or m["t"]) for m in ms) + PAD
        k = int(round(len(ms) * (1.0 - TEST)))
        split = ms[k]["t"] - 3.0 if 0 < k < len(ms) and TEST > 0 else t1 + 1.0
        out.append((mi, t0, t1, split))
    return out


def unseen(marks: list) -> list:
    """The marks of one recording that training never sees."""
    st = {mi: sp for mi, _, _, sp in stretches(marks)}
    return [m for m in marks if m["t"] >= st[m["mission"]]]


def trained_until(rec_marks: dict) -> dict:
    """{recording: [(t0, t_split)]}: the marked stretches training may use (a held-out recording's marked part joins training)."""
    return {r: [(t0, sp) for _, t0, _, sp in stretches(ms)] for r, ms in rec_marks.items()}


def signature() -> str:
    """Changes when any mark that training sees changes (for caches built from marks)."""
    import hashlib
    h = hashlib.sha1()
    for m in load_marks():
        h.update(repr((m["recording"], m["mission"], round(float(m["t"]), 2), m["kind"], m.get("t_end"), m.get("reason"))).encode())
    return h.hexdigest()[:12]


def standins(path: str) -> list:
    """[(t, data)] game events to add to an old recording: the kill each "hit" mark was made on. Only when the recording
    itself holds no kills (made before the mod logged them)."""
    if not ON:
        return []
    name = os.path.basename(path)
    marks = next((ms for r, ms in by_recording().items() if r == name or _same_file(_rec_path(r), path)), None)
    if not marks:
        return []
    out = []
    for m in marks:
        if m["kind"] != "hit":
            continue
        why = str(m.get("why") or m.get("reason") or "")
        if why == "blast or ability":
            out.append((float(m["t"]) - 0.3, {"event": "ability", "standin": True}))
        else:
            out.append((float(m["t"]) - 0.3, {"event": "kill", "kind": REASON_KIND.get(why, "special"), "standin": True}))
    return out


# ── the moves, as kinds a mark can ask for ──────────────────────────────────────────────────────────────────
def kinds_of(c, row, dec: float) -> list:
    """[(mark kind, when it arrives in the strip's seconds)] for one move (conductor_net.candidates tuple + its
    feedback.table row). A move can answer more than one kind of mark."""
    from . import feedback as FB
    C, name, ct, join = FB.C, c[0], float(c[4]), c[6]
    if join == "keep" or name.endswith("stays)"):
        return []
    lay = ((c[2] or {}).get("layers") or [{}])[0] if isinstance(c[2], dict) else {}
    t0, t1 = float(lay.get("t0", ct)), float(lay.get("t1", ct))
    if SI.is_back(c):
        return [("back", ct)]                                # music back on the next bar (nn/state_in.py): the music is back at ct
    if join == "stem remix":
        if row[C["music out"]] > 0.5:
            return [("nothing", t0), ("back", t1)]          # silent from t0, the music back at t1
        return [("calm", t0), ("build", t1)]                 # a part taken out: calmer from t0, back in (the arrival) at t1
    if join == "layer":
        k = name.lower()
        if "riser" in k:
            return [("build", ct)]
        if "hook" in k:
            return []
        return [("hit", ct)]                                 # hit, big hit, fill, stinger
    if join == "insert":
        k = name.lower()
        return [("build", ct)] if "build" in k else [("calm", ct)] if "breakdown" in k else [("hit", ct)]
    land = int(np.argmax(row[:6])) if row[:6].max() > 0 else -1
    out = [("song", ct)] if row[C["song change"]] > 0.5 else []
    if land >= FB.HORDE:
        out.append(("drop", ct))
    elif land == 2:
        out.append(("build", ct + 8.0))                      # into its build-up: the arrival is where the build ends
    elif 0 <= land < FB.SKIRMISH:
        out.append(("calm", ct))
    return out


# 2026-12-18 user: the marker's guesses (review/marks_rough, nn/marker.py) on missions the user has not marked train
# too, as a weaker reward. Training only, opt-in. Only the kinds the marker finds well (builds, no-music stretches; its
# hits are near chance); not the ones the user deleted; never on the unseen missions (cache/nn/holdout.json), so the
# checks stay clean.
# C6 (CONDUCTOR_FB_GUESS_CHECK=1): guesses are used per kind with the weights guess_check measured (leave-one-mission-out; build,
# calm, drop in; no hit / song / keep; no music at mission start only, 0.3). Implies CONDUCTOR_MARKS_ROUGH. A missing or stale
# guess_check.json (marks changed since) means no guesses at all.
GUESS_CHECK = os.environ.get("CONDUCTOR_FB_GUESS_CHECK", "0") == "1"
ROUGH_ON = os.environ.get("CONDUCTOR_MARKS_ROUGH", "0") == "1" or GUESS_CHECK
if os.environ.get("CONDUCTOR_KNOWN", "0") == "1":            # 2026-12-27 (nn/known.py): the guesses were made knowing what came after
    ROUGH_ON = False
W_ROUGH = float(os.environ.get("CONDUCTOR_W_ROUGH", "0.3"))       # times the user's own mark weights
ROUGH_USE = tuple(os.environ.get("CONDUCTOR_ROUGH_KINDS", "build,nothing").split(","))


# 2026-12-19 (plan B1b, issue I16, user decision 2): "No music usually sits right at the start of a mission and between
# airlocks / checkpoints." Training only, opt-in: CONDUCTOR_FB_ROUGH_PLACES=1 keeps a guessed "no music" stretch only where
# it lies in such a place (nn/airlock.places: the first CONDUCTOR_FB_ROUGH_START_S s of a mission, and each gate visit on
# recordings that carry zone telemetry), cuts it where enemies arrive and drops what is left under ROUGH_MIN_S. Guessed
# builds are untouched. Off: the guesses are used exactly as before.
ROUGH_PLACES = os.environ.get("CONDUCTOR_FB_ROUGH_PLACES", "0") == "1"
ROUGH_START_S = float(os.environ.get("CONDUCTOR_FB_ROUGH_START_S", "60") or 60)
ROUGH_MIN_S = 4.0
# 2026-12-19 (plan B1b, issue I16): a real "no music" mark is scored by how much of it a move keeps silent, and silence
# running past its end costs. Training only, opt-in (CONDUCTOR_FB_MARK_SILENCE=1); the tolerance is one bar. For
# [a, b] marked and a music-out move silent over [g, end]:
#   W_MARK * clip((silence inside the mark - silence after b + tol - silence before a - tol) / (b - a), -1, 1)
# and, while a music-out move of its own is running (the state, nn/state_in.py):
#   staying out      +W_MARK while the music can still be brought back by b + tol (a later bar line, or its own end),
#                    -W_MARK once it would run past
#   music back at tb +W_MARK from b - tol on, before that -W_MARK * (b - tol - tb) / (b - a)
MARK_SILENCE = os.environ.get("CONDUCTOR_FB_MARK_SILENCE", "0") == "1"


def _places_table(names=None) -> dict:
    """nn/airlock.table (None: every recording; cached in cache/nn/airlocks.json). Tests swap this for a cache-less read."""
    from . import airlock as AL
    return AL.table(names=None if names is None else set(names))


def _in_places(tab: dict, rec_file: str, mi: int, m: dict, crowd_of: str) -> list:
    """A guessed "no music" mark, as the parts of it that lie where silence belongs: [mark] (maybe several, maybe none).
    rec_file: the recording the guess was made on; crowd_of: the name training knows it by (its crowd is read there)."""
    from . import airlock as AL, feedback as FB
    t0, t1 = float(m["t"]), float(m.get("t_end") or m["t"])
    out = []
    for n_, (a, b, why) in enumerate(AL.clip(t0, t1, AL.places(tab, rec_file, int(mi), start_s=ROUGH_START_S))):
        hit = FB.arrival(crowd_of, a, b)                     # enemies arrive: the silence ends there
        if hit is not None:
            b = min(b, hit)
        if b - a >= ROUGH_MIN_S:
            out.append(dict(m, t=float(a), t_end=float(b), place=why, id=m.get("id") if n_ == 0 else f"{m.get('id')}.{n_}"))
    return out


def rough_by_recording(names, use=None) -> dict:
    """{recording file name as training knows it: [guess marks]} for the missions the user has not marked."""
    import glob
    import json
    try:
        hold = set(json.load(open(os.path.join(HERE, "cache", "nn", "holdout.json"))).get("hold") or [])
    except (OSError, ValueError):
        hold = set()
    own = {(m["recording"], m["mission"]) for m in load_marks()}
    out = {}
    tab = None                                           # ROUGH_PLACES: the zones of the recordings, read once
    use = ROUGH_USE if use is None else tuple(use)
    dirs = [os.path.join(HERE, "review", "marks_rough")] + ([os.path.join(HERE, "cache", "nn", "marker", "rough_train")] if GUESS_CHECK else [])
    for p in sorted(f for dd in dirs for f in glob.glob(os.path.join(dd, "*.json"))):
        try:
            d = json.load(open(p, encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rec, mi = d.get("recording"), d.get("mission")
        if not rec or mi is None or (rec, mi) in own:
            continue
        try:
            gone = set(json.load(open(os.path.join(HERE, "review", "marks", f"{rec}_m{mi}.json"), encoding="utf-8")).get("rough_dismissed") or [])
        except (OSError, ValueError):
            gone = set()
        name = rec + ".jsonl"
        if names is not None and name not in names:
            name = next((n for n in names if _same_file(_rec_path(n), _rec_path(name))), None)
        if name is None or name in hold:
            continue
        for m in d.get("marks") or []:
            if m.get("kind") in use and m.get("id") not in gone:
                if (ROUGH_PLACES or GUESS_CHECK) and m.get("kind") == "nothing":
                    if tab is None:
                        tab = _places_table(None)
                    rf = rec + ".jsonl" if rec + ".jsonl" in tab else name
                    for x in _in_places(tab, rf, int(mi), m, name):
                        out.setdefault(name, []).append(dict(x, recording=rec, mission=int(mi)))
                    continue
                out.setdefault(name, []).append(dict(m, recording=rec, mission=int(mi)))
    for v in out.values():
        v.sort(key=lambda m: m["t"])
    return out


def score_rough(moments: list, cands: list, Tb, dec: float, names):
    """score() on the guesses, all trained (no unseen share), times W_ROUGH."""
    global TEST
    if GUESS_CHECK:
        return _score_guess_check(moments, cands, Tb, dec, names)
    rm = rough_by_recording(names)
    keep, TEST = TEST, 0.0
    try:
        S, n = score(moments, cands, Tb, dec, rm)
    finally:
        TEST = keep
    n["guess marks"] = n.pop("marks")
    if GOALS:                                    # 2026-12-19: guesses only reward the moves they suggest, never penalise
        n["guess penalties clipped"] = int((S < 0).sum())
        S = np.maximum(S, 0.0)
    return S * W_ROUGH, n


def _score_guess_check(moments, cands, Tb, dec, names):
    """Per-kind guess rewards: each kind with a weight in guess_check.json, scored alone, times its own weight; rewards only."""
    global TEST
    from . import guess_check as GC
    W = GC.weights_for_training()
    tot, info = None, {"guess weights": W}
    keep, TEST = TEST, 0.0
    try:
        for kind, w in W.items():
            S, n = score(moments, cands, Tb, dec, rough_by_recording(names, use=(kind,)))
            S = np.maximum(S, 0.0) * w
            tot = S if tot is None else tot + S
            info["guess marks " + kind] = n.get("marks", 0)
    finally:
        TEST = keep
    print("[mark_reward] guesses loaded: " + ", ".join(f"{k} {info.get('guess marks ' + k, 0)}" for k in ("calm", "drop", "build", "nothing"))
          + f" (weights {W})", flush=True)
    if tot is None:
        tot = np.zeros((len(moments), len(cands[0])), np.float32)
    info["guess marks"] = sum(v for k, v in info.items() if k.startswith("guess marks "))
    return tot, info


# 2026-12-19 user interview: "marks always win". Training only, opt-in (CONDUCTOR_GOALS_1219=1): where a mark has a move in
# reach, the rule rewards (your points, mission-end synthetic marks) are scaled by RULE_W (0 = the mark alone decides), and the
# decisions in a marked stretch come up OVERSAMPLE times as often in training (conductor_net). The guesses' losses are clipped.
GOALS = os.environ.get("CONDUCTOR_GOALS_1219", "0") == "1"
# 2026-12-19 user, second interview: marks are rough TRANSITION POINTS (timing + kind), aspirational, not how verbose the
# conductor is and not the intensity: "the intensity and how the remixing happens is still entirely up to the rule-based
# stuff". So the rules and the judge stay fully on (RULE_W 1, no override); a mark only rewards a move of its kind landing
# within +/- 1 bar of it; other moves in the stretch are never penalised by marks ("that doesn't mean you can't do anything
# else"). A drop is a "drop in" (into intensity) or a "drop out" (into calm); old drop marks are sorted by the game.
RULE_W = float(os.environ.get("CONDUCTOR_MARK_RULE_W", "1.0"))
OVERSAMPLE = float(os.environ.get("CONDUCTOR_MARK_OVERSAMPLE", "10"))
OVERRIDE_ALL = GOALS and os.environ.get("CONDUCTOR_MARK_OVERRIDE_ALL", "0") == "1"   # superseded: off unless asked
LOOSE = GOALS                                   # +/- 1 bar, reward only, drop in / out


def _bar_s(m) -> float:
    """One bar of the song playing at this decision, s (2.0 if unknown)."""
    try:
        from . import feedback as FB, gpu_routes as GR
        st = GR.struct().get(m["key"])
        return float((FB._song(m["key"], st).get("bar") if st is not None else None) or 2.0)
    except Exception:
        return 2.0


def drop_way(moments: list, rec: str, t: float) -> str:
    """'in' or 'out' for an old 'drop' mark: out when the crowd falls away after it (fewer than 6 near on average over the
    next 8 s and under 60 % of the 4 s before), else in."""
    best, bi = 1e9, -1
    for i, m in enumerate(moments):
        if m.get("aug") or m["src"].split("@")[0] != rec:
            continue
        tg = float(m.get("tg", m["src"].split("@")[1]))
        if abs(tg - t) < best:
            best, bi = abs(tg - t), i
    if bi < 0 or best > 6.0:
        return "in"
    from .conductor_net import DEC
    from .decisions import TICK
    g = moments[bi]["game"]
    tg = float(moments[bi].get("tg", moments[bi]["src"].split("@")[1]))
    d = int(round((DEC + (t - tg)) / TICK))
    if len(g) <= d + 1:
        return "in"
    foe = np.asarray(g[:, 10], np.float64) * 30.0
    before = foe[max(0, d - int(4.0 / TICK)):d + 1].mean()
    after = foe[d:d + int(8.0 / TICK)].mean()
    return "out" if after < 6.0 and after < 0.6 * max(before, 1e-6) else "in"


def decided(S) -> np.ndarray:
    """(moments,) bool: a user mark has a move in reach here (one of its moves wins by the mark, keep in a "leave it" stretch
    included) - the mark decides these, not the rules."""
    return (np.asarray(S) > 0).any(1)


def marks_win(S, ms, rids, not_aug, rule_rows):
    """Takes the rule rewards off where a mark decides (in place on S, the teachers' scores per training moment).
    ms: score() on the real moments; rids: training moment -> real moment; not_aug: (moments,) bool; rule_rows(q) = the rule
    rewards already in S for training moments q. Returns (rule_x, decided): what the rules still count per moment (RULE_W where
    a mark decides, else 1) - scale every later rule reward by it - and the mask."""
    dec = decided(ms)[rids] & not_aug
    rule_x = np.ones(len(rids), np.float32)
    if dec.any():
        q = np.flatnonzero(dec)
        S[q] -= (1.0 - RULE_W) * rule_rows(q)
        rule_x[q] = RULE_W
    return rule_x, dec


def oversample(marked) -> np.ndarray:
    """Sampling weight per training moment: OVERSAMPLE in a marked stretch, else 1."""
    return np.where(np.asarray(marked, bool), OVERSAMPLE, 1.0).astype(np.float32)


def in_stretch(moments: list, rec_marks: dict) -> np.ndarray:
    """(moments,) bool: the decision sits in a marked stretch training may use (before its unseen share)."""
    tu = trained_until(rec_marks)
    out = np.zeros(len(moments), bool)
    for i, m in enumerate(moments):
        rec = m["src"].split("@")[0]
        if m.get("aug") or rec not in tu:
            continue
        tg = float(m.get("tg", m["src"].split("@")[1]))
        out[i] = any(a <= tg < b for a, b in tu[rec])
    return out


def _gt(m, tg: float, x: float, dec: float) -> float:
    """Game time of clip time x of the moment m whose decision (clip time dec) is at game time tg.
    A made-up copy that carries its time warp (m["warp"] = (r, shift in ticks, crowd scale), set by conductor_net.run with
    CONDUCTOR_TGT_MARK_COPIES=1; tg = its real moment's): the game time its own, warped game shows at x, as
    selftrain.augment built the strip and feedback._ahead reads it. No warp on the moment: as ever."""
    w = m.get("warp") if m is not None else None
    if w is not None:
        from .decisions import TICK
        return tg + (x - dec) / float(w[0]) - float(w[1]) * TICK
    return tg + (x - dec)


def _comeback(c, row, ks, back, tg, dec, spans, m=None) -> float:
    """COMEBACK: how this move brings the music back at the end of a "no music" stretch (0 = it doesn't)."""
    from . import feedback as FB
    C = FB.C
    adj = 0.0
    for kk, a, b in spans:
        if kk != "nothing" or not (a <= tg <= b + COMEBACK_S):
            continue
        if back is not None and b - 2.0 <= back <= b + COMEBACK_S + 4.0:
            adj = min(adj, -0.5 * W_BACK)                    # the same song's parts back in, mid-song
            continue
        arr = [_gt(m, tg, t, dec) for k, t in ks if k != "nothing"]
        if not arr or not any(b - 1.0 <= g <= b + COMEBACK_S for g in arr):
            continue
        if row[C["song change"]] > 0.5:
            land = int(np.argmax(row[:6])) if row[:6].max() > 0 else -1
            bars = float(row[C["bars long"]]) * 4.0
            if 0 <= land < FB.SKIRMISH and bars >= 3.99:
                adj = max(adj, W_BACK)                       # a song afresh, calm / build-up, a long blend
            elif land >= FB.SKIRMISH or bars < 2.0:
                adj = min(adj, -0.5 * W_BACK)
        else:
            adj = min(adj, -0.5 * W_BACK)                    # straight back into the same song
    return adj


def score(moments: list, cands: list, Tb, dec: float, rec_marks: dict):
    """(len(moments), moves) to add to the teachers' scores, and a count of what was judged.
    moments: the real ones (src "recording@t", tg = the decision's game time); cands[i]: its moves; Tb[i]: feedback.table."""
    A = Tb.shape[1]
    S = np.zeros((len(moments), A), np.float32)
    n = {"decisions in a marked stretch": 0, "with a mark in reach": 0, "marks": int(sum(len(v) for v in rec_marks.values()))}
    info = {r: (ms, stretches(ms)) for r, ms in rec_marks.items()}
    ways = {}                                            # LOOSE: (recording, mark t) -> "in" / "out" for every drop mark
    if LOOSE:
        for r, (ms, _) in info.items():
            for x in ms:
                if x["kind"] == "drop" and x.get("way") in ("in", "out"):   # set on the marking page
                    ways[(r, float(x["t"]))] = x["way"]
                elif x["kind"] == "drop":
                    ways[(r, float(x["t"]))] = drop_way(moments, r, float(x["t"]))
        n["drop marks in / out"] = [sum(v == "in" for v in ways.values()), sum(v == "out" for v in ways.values())]
    for i, m in enumerate(moments):
        rec = m["src"].split("@")[0]
        if rec not in info or m.get("aug"):
            continue
        ms, st = info[rec]
        tg = float(m.get("tg", m["src"].split("@")[1]))
        span = next(((t0, t1) for _, t0, t1, _ in st if t0 <= tg <= t1), None)
        if span is None:
            continue
        n["decisions in a marked stretch"] += 1
        pts = {k: np.array([x["t"] for x in ms if x["kind"] == k], np.float64) for k in POINT}
        tol = dict(TOL)
        if LOOSE:                                        # a drop in = into intensity, a drop out = into calm; +/- 1 bar
            dr = [(float(x["t"]), ways.get((rec, float(x["t"])), "in")) for x in ms if x["kind"] == "drop"]
            pts["drop"] = np.array([t for t, w in dr if w == "in"], np.float64)
            pts["calm"] = np.concatenate([pts["calm"], np.array([t for t, w in dr if w == "out"], np.float64)])
            tol = {k: _bar_s(m) for k in TOL}
        spans =[(x["kind"], float(x["t"]), float(x.get("t_end") or x["t"])) for x in ms if x["kind"] in ("nothing", "keep")]
        reach = False
        rest_sp = rest_end = back_g = None               # MARK_SILENCE: its own music-out move is running over a mark
        if MARK_SILENCE:
            tol_s = _bar_s(m)
            run = next((r for r in m.get("runs") or () if r[0] == "rest" and r[1] <= dec + 1e-6 < r[2]), None)
            if run is not None:
                rest_end = _gt(m, tg, float(run[2]), dec)
                rest_sp = next(((a, b) for kk, a, b in spans if kk == "nothing" and a - tol_s <= tg <= b + tol_s + COMEBACK_S), None)
        for j, c in enumerate(cands[i][:A]):
            best, worst = 0.0, 0.0
            ks = kinds_of(c, Tb[i, j], dec)
            back = next((_gt(m, tg, arr, dec) for k, arr in ks if k == "back"), None)
            ks = [x for x in ks if x[0] != "back"]
            if MARK_SILENCE and rest_sp is not None and SI.is_back(c) and back is not None:
                a, b = rest_sp                                   # music back while its music-out move runs over a mark
                v_ = W_MARK if back >= b - tol_s else -W_MARK * (b - tol_s - back) / max(1e-6, b - a)
                best, worst = max(best, v_), min(worst, v_)
                back_g = back
            for k, arr in ks:
                g = _gt(m, tg, arr, dec)
                if k == "nothing":
                    sp = next(((a, b) for kk, a, b in spans if kk == "nothing" and a - 4.0 <= g <= b - 2.0), None)
                    if sp is None:
                        worst = min(worst, -W_MISS)
                        continue
                    a, b = sp                                    # the share of the stretch it really stays silent for
                    end = b if back is None else back
                    if MARK_SILENCE:                             # ... less what runs past its end, or starts before it
                        inside = max(0.0, min(end, b) - max(g, a))
                        over, early = max(0.0, end - (b + tol_s)), max(0.0, min(end, a - tol_s) - g)
                        v_ = W_MARK * float(np.clip((inside - over - early) / max(1e-6, b - a), -1.0, 1.0))
                        best, worst = max(best, v_), min(worst, v_)
                        continue
                    cover = max(0.0, min(end, b) - max(g, a)) / max(1e-6, b - a)
                    best = max(best, W_MARK * cover)         # (a later decision can go silent again: no extra loss)
                    continue
                d = float(np.min(np.abs(pts[k] - g))) if len(pts[k]) else 1e9
                if d <= tol[k]:
                    best = max(best, W_MARK * (1.0 - 0.5 * d / tol[k]))
                elif span[0] <= g <= span[1] and not LOOSE:      # LOOSE: other moves elsewhere are the rules' business
                    worst = min(worst, -W_MISS)
            if ks:
                g0 = _gt(m, tg, min(a for _, a in ks), dec)
                for kk, a, b in spans:                           # heard inside a "no music" / "leave it" stretch
                    if a <= g0 <= b and not (kk == "nothing" and any(k == "nothing" for k, _ in ks)):
                        worst = min(worst, -W_MARK)
            S[i, j] = best if best > 0 else worst
            if COMEBACK:
                adj = _comeback(c, Tb[i, j], ks, back, tg, dec, spans, m)
                if adj:
                    S[i, j] += adj
                    best = max(best, adj)
            reach = reach or best > 0
        keep = 0.0
        if reach:
            n["with a mark in reach"] += 1
            keep = -W_SKIP
        for kk, a, b in spans:
            if a <= tg <= b:
                keep = W_MARK if kk == "keep" else min(keep, -W_SKIP)
        if rest_sp is not None:                          # staying out: right while the music can still be back in time
            a, b = rest_sp
            nxt = (back_g if back_g is not None else tg) + tol_s     # the bar line after the one "music back" takes now
            keep = W_MARK if (nxt <= b + tol_s or rest_end <= b + tol_s) else -W_MARK
            n["decisions in its own silence over a mark"] = n.get("decisions in its own silence over a mark", 0) + 1
        S[i, 0] = keep
    return S, n
