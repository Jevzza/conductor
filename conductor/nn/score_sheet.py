"""One score sheet (2026-12-28 user: a simple self-learning loop that is reasonable). What is heard over a mission, in points a
second, straight from docs/goals.md "Listening round 1" and the clash rule. The loop (nn/practice.py) learns from nothing else,
so a new wish of the user changes this page and never adds a lesson. The weights were set before looking at how they do on
the user's rated clips (check()); they are in seconds of clearly wrong music.

  level     the music against the game. A fight (nn/clash.py: together with a group, or a boss): intense. Enemies near, no
            fight: medium. Nobody: calm, medium is fine. Far off costs 1 a second, a step off less.
  clash     an intense part that begins as they meet: a bonus, by nn/clash.worth(); only after CALM_S s without any (already
            intense: a jump there earns nothing, keep playing), and only if it stays for LAST_S s
  move      every change of part or song costs a little, so it must be worth it; a song left early costs more
            another song comes in over 4 bars or more ("so you know it's coming"): sudden costs extra. A song past its length, or going round the same 32 s, costs by the second
  dip       drums / bass / melody out: right only while something holds or throws the player, back as it lets go (late costs by
            the second). Else a miss; for a hold that turned out shorter than 1 s: nothing, nobody could know
  hit       a piece of the song on top: right on a big or medium game moment (by the next bar), else a miss; again within 8 s: a miss. Already intense: worth nothing, just keep playing
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

DT = 0.1
# want -> heard: calm, medium, intense
LEVEL = 2.0 * np.array([[0.0, 0.0, -1.0], [-0.3, 0.0, -0.8], [-1.0, -0.6, 0.0]])
UP_S, DOWN_S = 2.0, 5.0                                     # the music may take this long to follow a fight up / down
CLASH, JUMP, SONG, SHORT, OVER = 4.0, 2.0, 3.0, 6.0, 1.0
SUDDEN, LEAD_S = 4.0, 6.0
CALM_S = 5.0
CHOP, EARLY, LAST_S, BAR_S = 2.0, 0.5, 2.0, 2.5
LATE = 1.0                                                   # a second, for music still out after they let go
DIP_BAD, DIP_GOOD, HIT_BAD, HIT_GOOD, SILENT, SILENT_CALM = 5.0, 2.0, 1.5, 1.0, 2.0, 0.4
JOIN, JOIN_OK = 20.0, 0.2                                     # nn/join_ear.py: untouched music scores about 0.22, joins the user called bad 0.08
NEAR, HELD_S, LAND_S, PILE_S = 4.0, 1.0, 0.7, 8.0


def level_of(part, heard):
    """0 calm, 1 medium, 2 intense, -1 nothing: the part playing (feedback.ROLES), or what a blend lets through"""
    lv = np.where(part >= 4, 2, np.where(part >= 2, 1, np.where(part >= 0, 0, np.where(part == -2, 1, -1))))
    return lv if heard is None else np.where(heard >= 0, heard, lv)


def wanted(t, foe, boss, met):
    """2 a fight, 1 enemies near, 0 nobody. t and met on the same clock"""
    from . import clash as CL, fight as FT
    eng = CL.since(t, met) <= FT.HOLD_S + 1e-6
    return np.where(boss | eng, 2, np.where(foe >= NEAR, 1, 0))


def points(r: dict) -> tuple:
    """r: t, foe, boss, part, heard (or None), mel, lay (arrays on one clock); met (times together), held [(from, to)], moments
    [(t, tier)], moves [{at, until, kind: song | jump | dip | hit, song_s, song_len, bar}] -> (points per tick, {what: total})"""
    from . import clash as CL
    t = r["t"]
    n, out = len(t), np.zeros(len(t))
    parts = {}

    def add(what, at, v):
        out[int(np.clip(np.searchsorted(t, at), 0, n - 1))] += v
        parts[what] = parts.get(what, 0.0) + float(v)
    lv = level_of(r["part"], r["heard"])
    if r.get("thin") is not None:                                # "peak" on paper with the bass gone is not heard as intense
        lv = np.where(r["thin"] & (lv == 2), 1, lv)
    silent = (lv < 0) | (r["mel"] < 0.05) & (r["lay"] < 0.05)
    want = wanted(t, r["foe"], r["boss"], r["met"])
    ago = lambda k: np.r_[np.full(min(k, n), want[0]), want[:-k]][:n]
    x = LEVEL[want, np.maximum(lv, 0)]
    up, dn = int(UP_S / DT), int(DOWN_S / DT)
    for k in range(5, dn + 1, 5):                                # it just changed: what was right a moment ago still is
        w = ago(k)
        x = np.maximum(x, np.where((w > want) | (k <= up), LEVEL[w, np.maximum(lv, 0)], -9.0))
    x = np.where(silent, np.where(want == 0, -SILENT_CALM, -SILENT), x) * DT
    if r.get("until") is not None:                             # a won mission ends its own way: not judged here
        x = np.where(t < r["until"], x, 0.0)
    out += x
    parts["level"] = float(x.sum())
    for what in ("song overstayed", "round and round"):           # every second past the song's length + 30 s; inside the same 32 s for over 64 s
        if r.get(what) is not None:
            y = np.where(r[what] & (x <= 0) & ((t < r["until"]) if r.get("until") is not None else True), -OVER * DT, 0.0)
            out += y
            parts[what] = float(y.sum())
    hot = lv == 2
    ons = t[[i for i in np.flatnonzero(hot[1:] & ~hot[:-1]) + 1 if not hot[max(0, i - int(CALM_S / DT)):i].any() and hot[i:i + int(LAST_S / DT)].all()]]
    for c in CL.clashes(r["met"]):
        if t[0] + 2 <= c <= t[-1] and not r["boss"][int(np.searchsorted(t, c)) - 1] and len(ons):
            w = CL.worth(ons - c, 1.0, True)
            i = int(w.argmax())
            if w[i] > 0:
                add("clash", ons[i], CLASH * float(w[i]))
    big = [m for m, tier in r["moments"] if tier in ("major", "medium")]
    held = [(a, b) for a, b in r["held"] if b - a >= HELD_S]
    last, used, shown = -1e9, set(), set()
    for m in sorted(r["moves"], key=lambda q: q["at"]):
        at, k = m["at"], m["kind"]
        if not t[0] <= at <= t[-1] or r.get("until") is not None and at >= r["until"]:
            continue
        paid = m.get("t", at)                      # what a move costs is booked when it was chosen
        if m.get("q") is not None:
            add("how the join sounds", paid, float(np.clip(JOIN * (m["q"] - JOIN_OK), -4.0, 0.0)))
        if k == "out":
            add("moves", paid, -JUMP)
        if k in ("song", "jump"):
            add("moves", paid, -(SONG if k == "song" else JUMP))
            if k == "song":
                add("sudden song change", paid, -SUDDEN * float(np.clip(1.0 - (m["until"] - at) / LEAD_S, 0.0, 1.0)))
            if k == "song" and m.get("song_len") and not m.get("may leave"):
                f = (m.get("song_s") or 0.0) / m["song_len"]
                add("song left early", paid, -SHORT * max(0.0, 1.0 - f / 0.8))
        elif k == "dip":
            h, end = next(((a, b) for a, b in held if a - 0.5 <= at <= b), None), m.get("back t", paid)
            if h is not None:                                     # one drop-out shows a hold: out until they let go. Out and in again is chopping
                add("dips", paid, DIP_GOOD if h not in shown else -CHOP)
                off = m["until"] - h[1]                           # booked on whoever chose the way back
                if off > LAND_S:                                  # the next bar line after they let go is as good as can be done
                    add("dips", end, -LATE * float(np.clip(off - BAR_S, 0.0, 7.0)))
                elif off < -LAND_S:
                    add("dips", end, -EARLY * float(min(-off - LAND_S, 6.0)) if h not in shown else 0.0)
                elif h not in shown:
                    add("dips", end, DIP_GOOD)
                shown.add(h)
            elif any(a - 0.5 <= at <= b or a - 0.5 <= paid <= b for a, b in r["held"]):       # chosen while held, but over before the bar line, or in no
                add("dips", end, -LATE * float(np.clip(m["until"] - at - BAR_S, 0.0, 7.0)))     # time: nobody could know. Staying out after it costs
            else:
                add("dips", paid, -DIP_BAD)
        elif k == "hit":
            i = next((i for i, a in enumerate(big) if i not in used and -0.3 <= at - a <= m.get("bar", 2.0) + 0.5), None)
            on = lv[int(np.clip(np.searchsorted(t, at - 0.3), 0, n - 1))] == 2
            add("hits", paid, (0.0 if on else HIT_GOOD) if i is not None and at - last >= PILE_S else -HIT_BAD)
            if i is not None:
                used.add(i)
            last = at
    return out, parts


def moves_of(cues, net_moves) -> list:
    """The moves of a render (net_director.snippet / scoreboard.Recorder) as points() wants them, on the render's clock"""
    out = []
    for q in cues or []:
        if q.get("net") and q.get("action", "play") == "play":
            at = float(q["t"]) + float(q.get("delay") or 0.0)
            out.append({"t": float(q["t"]), "at": at, "until": at + float(q.get("dur") or 0.0), "kind": "jump" if q.get("same_song") else "song",
                        "song_s": q.get("song_s"), "song_len": q.get("song_len")})
    back = [(float(m["at"]), float(m["t"])) for m in net_moves or [] if m["kind"] == "music back"]
    for m in net_moves or []:
        if m["kind"] not in ("remix", "insert", "layer", "music out"):
            continue
        at, u, q = float(m["at"]), max(float(m["until"]), float(m["at"])), {}
        b = next((b for b in back if at < b[0] < u), None)       # it was ended before its time
        if b is not None:
            u, q = b[0], {"back t": b[1]}
        hot = m["kind"] == "insert" and str(m["name"]).split(" ")[-1] in ("horde", "peak")     # a short drop: a hit, not a dip
        out.append({"t": float(m["t"]), "at": at, "until": u, "kind": "hit" if hot or m["kind"] == "layer" else "out" if m["kind"] == "music out" else "dip", **q})
    return out


_SIG: dict = {}
HELD = ("pounced", "netted", "mutant_charged", "knocked_down", "grabbed", "consumed", "warp_grabbed", "catapulted", "hogtied", "dead")


def holds(path: str, a: float, b: float) -> list:
    """[(from, to)] something held, threw or downed the player (fight.HELD, and out of the game)"""
    out, on = [], None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if '"state"' not in line:
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue
            t, g = float(d.get("t") or 0), str(d.get("group"))
            if t > b:
                break
            if d.get("k") != "state" or "player" not in g or "state" not in g:
                continue
            h = str(d.get("value")) in HELD
            if h and on is None:
                on = t
            elif not h and on is not None:
                out.append((on, t))
                on = None
    if on is not None:
        out.append((on, b))
    return [(x, y) for x, y in out if y > a]


def of_render(rep: dict, start: float) -> tuple:
    """(times on the render's clock, points per tick, r) of one saved render; start: its first second on the recording's clock"""
    from . import clash as CL
    from .seam import HERE
    c = {n: i for i, n in enumerate(rep["timeline cols"])}
    T = np.asarray(rep["timeline"], np.float64)
    t, rec = T[:, 0], rep["recording"].replace(".jsonl", "")
    key = (rec, round(start, 1), len(t))
    if key not in _SIG:
        _SIG[key] = holds(os.path.join(HERE, "recordings", rec + ".jsonl"), start, start + float(t[-1]))
    r = {"t": t, "foe": T[:, c["foe_20"]], "boss": T[:, c["boss"]] > 0, "part": T[:, c["part"]].astype(int),
         "heard": T[:, c["heard"]].astype(int) if "heard" in c else None, "mel": T[:, c["top (melody) target"]],
         "lay": T[:, c["drums+bass (layer) target"]], "met": CL.met(rec + ".jsonl") - start, "held": [(a - start, b - start) for a, b in _SIG[key]],
         "moments": [(m["t"], m.get("tier")) for m in rep.get("moments") or []], "moves": moves_of(rep["cues"], rep.get("net moves"))}
    return t, points(r)[0], r


def cut(r: dict, a: float, b: float) -> dict:
    k = (r["t"] >= a) & (r["t"] < b)
    out = {x: (v[k] if isinstance(v, np.ndarray) and len(v) == len(k) and x != "met" else v) for x, v in r.items()}
    out["met"] = r["met"][(r["met"] >= a - 30) & (r["met"] < b)]
    return out


def check(folder: str, answers: str, keys: dict) -> None:
    """Does the sheet agree with the user? answers: review/gate/answers.json; keys: {round: key file}"""
    from . import scoreboard as SB
    A, stem = json.load(open(answers, encoding="utf-8")), "darktide_2026-12-14_214214"
    start = {(f[:-6], k): a for f, k, a, _ in SB.held_out(SB.parse_set("12x1")[0])}
    R, rows = {}, []

    def clip(net, m, a):
        if (net, m) not in R:
            rep = json.load(open(os.path.join(folder, f"{net}_r1_{stem}_m{m}_rec.json"), encoding="utf-8"))
            rep.setdefault("recording", stem)
            r = R[net, m] = of_render(rep, start[(stem, m)])[2]
            from . import ear_gate as EG
            low = EG.bass(os.path.join(folder, f"{net}_r1_{stem}_m{m}.mp3"))
            r["thin"] = low[np.clip(r["t"].astype(int), 0, len(low) - 1)] <= -EG.SAG_DB
        _, p = points(cut(R[net, m], a, a + 28.0))
        return sum(p.values()), {k: round(v, 1) for k, v in p.items() if abs(v) > 0.05}
    for rd in ("r1", "r2"):
        for c in json.load(open(keys[rd], encoding="utf-8")):
            u = A[rd][str(c["id"])]
            v, p = clip(c["net"], c["m"], c["a"] if "a" in c else c["t"] - 13)
            rows.append((v, u["expect"] == "yes", {"bad": 0, "okay": 1, "good": 2}[u["sound"]], f"{rd} #{c['id']}", p))
    for v, y, s, n, p in sorted(rows, key=lambda x: -x[0]):
        print(f"{v:7.1f}  {'YES' if y else 'no '} {('bad', 'okay', 'good')[s]:4s} {n:7s} {p}")
    v, y, s = (np.array([r[i] for r in rows], float) for i in (0, 1, 2))
    auc = lambda a, b: float(np.mean([(p > q) + 0.5 * (p == q) for p in a for q in b]))
    print(f"a clip you'd expect above one you would not: {auc(v[y > 0], v[y == 0]):.0%} (chance 50 %); good above bad sound: {auc(v[s == 2], v[s == 0]):.0%}")
    for c in json.load(open(keys["h1"], encoding="utf-8")):
        a, b = clip(c["A"], c["m"], c["a"]), clip(c["B"], c["m"], c["a"])
        print(f"side by side #{c['id']}: user {A['h1'][str(c['id'])]['pick'] or '-':9s} sheet {'A' if a[0] > b[0] else 'B'}  A {a[0]:6.1f} B {b[0]:6.1f}  A {a[1]} | B {b[1]}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    check(sys.argv[1], sys.argv[2], {"r1": sys.argv[3], "r2": sys.argv[4], "h1": sys.argv[5]})
