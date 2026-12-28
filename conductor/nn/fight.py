"""A fight is what happens to the player, not how many enemies stand near (2026-12-25, listening round 1 + interview, docs/goals.md
"Listening round 1"). CONDUCTOR_REAL_FIGHT=1: training's targets, and three inputs of the net (so also in its switch file).

  engaged    kills rising or player_attack_intensity >= INTEN within the last HOLD_S s. Against ear_gate.wanted (which also knows the
             melee lock and the health / toughness drops) on the 12 held-out missions: the same 97 % of the time, "intense" 98 %.
  felt       the enemy count as the teachers read it: enemies near while nobody fights count as WAIT_NEAR at the most (medium music,
             never a crowd). A boss always counts as a fight.
  held       grabbed, thrown or down: from the recording's player_state (live: the same state, net_director._row).

No rule here plays anything: targets and inputs only.
"""
from __future__ import annotations

import os
import pickle

import numpy as np

ON = os.environ.get("CONDUCTOR_REAL_FIGHT", "0") == "1"
COLS = ("since the last blow", "held now", "held for")       # the net's inputs (feedback.table, the last ones)
FLAGS = ("wait", "contact", "held_now", "release_s", "in_fight")   # teachers only (feedback.flags)
KIND = ("end_s", "low_s")                                    # teachers only, per move (heard_table): when it is over; s without bass
INTEN, HOLD_S = 10.0, 4.0
NEAR, WAIT_NEAR = 4.0, 4.0                                   # enemies are near (ear_gate.NEAR); what they count as while nobody fights:
#                                                              x the made-up copies' largest crowd scale (1.7) still under a crowd (8)
WAIT_LEVEL = 1.7                                             # the crowd level then: medium (a fight is 1.8+, a lull 1.0-)
LULL_S = 4.0                                                 # nobody near for this long: calm is right (10 s before)
CONTACT_S = 3.0                                              # the first blow after a wait is this recent
LAND_S = 0.7                                                 # a drop-out ends this close to the release (ear_gate.LAND_S)
SEEN_S = 10.0                                                # as far back as the strip goes: the inputs' range
SAG_DB, SAG_FREE_S = 8.0, 1.0                                # bass this far under the song's own usual; for longer than this it costs
NO_RELEASE = 999.0
HELD = ("pounced", "netted", "mutant_charged", "grabbed", "consumed", "warp_grabbed", "catapulted", "knocked_down")
#                                                              (not "dead" / "hogtied": out of the game for a minute or more)


# ── the fight, from kills and attack intensity ──────────────────────────────
def blows(kills, inten) -> np.ndarray:
    kills, inten = np.asarray(kills, np.float64), np.asarray(inten, np.float64)
    b = inten >= INTEN
    b[1:] |= np.diff(kills) > 1e-6
    return b


def since(t, blow) -> np.ndarray:
    """s since the last blow at each time; 1e9 before the first"""
    t = np.asarray(t, np.float64)
    k = np.maximum.accumulate(np.where(blow, np.arange(len(t)), -1))
    return np.where(k >= 0, t - t[np.maximum(k, 0)], 1e9)


def engaged(t, kills, inten) -> np.ndarray:
    return since(t, blows(kills, inten)) <= HOLD_S + 1e-6


def cap(near, eng, boss):
    """the count as it is felt (floats, any shape)"""
    near = np.asarray(near)
    return np.where(np.asarray(eng) | np.asarray(boss), near, np.minimum(near, near.dtype.type(WAIT_NEAR)))


# ── one moment's own strip (m["game"], 0.4 s) ────────────────────────────────
def _strip(m) -> dict:
    s = m.get("_fight")
    g = m["game"]
    if s is None or s["of"] is not g:
        from .decisions import TICK
        t = np.arange(len(g)) * TICK
        boss = (g[:, 3] > 0.5) | (g[:, 8] > 0.5)
        ago = since(t, blows(g[:, 12] * 10.0, g[:, 13]))
        s = m["_fight"] = {"of": g, "ago": ago, "eng": ago <= HOLD_S + 1e-6, "boss": boss}
        s["near"] = cap(g[:, 10] * 30.0, s["eng"], boss)
    return s


def near(m) -> np.ndarray:
    """enemies near at every tick of the strip, as the teachers read them (off: the plain count)"""
    return _strip(m)["near"] if ON else m["game"][:, 10] * 30.0


def _d() -> int:
    from .decisions import TICK
    return int(10.0 / TICK)                                  # conductor_net.DEC


# ── what holds the player ──────────────────────────────────────────────────
_SPANS: dict = {}


def spans(rec: str) -> list:
    """[(from, to)] game times at which something held the player (HELD), from the recording"""
    if rec in _SPANS:
        return _SPANS[rec]
    from .seam import HERE
    from .. import moments as MO
    path = os.path.join(HERE, "recordings", rec)
    out = []
    if os.path.exists(path):
        f = os.path.join(HERE, "cache", "nn", "fight", rec + ".pkl")
        stamp = (2, HELD, os.path.getsize(path), os.path.getmtime(path))
        if os.path.exists(f):
            with open(f, "rb") as fh:
                was, out_ = pickle.load(fh)
            if was == stamp:
                _SPANS[rec] = out_
                return out_
        on = last = None
        for t, e in MO._events(path):
            last = t
            if e.kind != "state" or e.data.get("group") != "player_state":
                continue
            h = str(e.data.get("value")) in HELD
            if h and on is None:
                on = t
            elif not h and on is not None:
                out.append((float(on), float(t)))
                on = None
        if on is not None:
            out.append((float(on), float(last)))
        os.makedirs(os.path.dirname(f), exist_ok=True)
        tmp = f"{f}.{os.getpid()}"
        with open(tmp, "wb") as fh:
            pickle.dump((stamp, out), fh)
        os.replace(tmp, f)
    _SPANS[rec] = out
    return out


def held(m):
    """(s held so far or None, s until it lets go or NO_RELEASE), in the moment's own time. Live: m["held_s"], no future."""
    if "held_s" in m:
        return m["held_s"], NO_RELEASE
    src = str(m.get("src", ""))
    if "@" not in src or m.get("tg") is None:
        return None, NO_RELEASE
    tg = float(m["tg"])
    for a, b in spans(src.split("@")[0]):
        if a <= tg < b:
            from .feedback import _warp_of
            from .decisions import TICK
            r, sh, _ = _warp_of(m)
            return tg - a, max(0.0, (b - tg + sh * TICK) * r)
    return None, NO_RELEASE


def cols(m) -> list:
    """COLS for one moment: the same reading live and in training"""
    s, d = _strip(m), _d()
    ago = float(s["ago"][d]) if len(s["ago"]) > d else 1e9
    h = held(m)[0]
    return [min(1.0, ago / SEEN_S), float(h is not None), 0.0 if h is None else min(1.0, h / SEEN_S)]


def flags(m) -> list:
    """FLAGS for one moment"""
    from . import conductor_net as CN
    from .decisions import TICK
    s, d, boss = _strip(m), _d(), CN.boss_now(m)
    raw = m["game"][:, 10] * 30.0
    if len(raw) <= d:
        return [0.0, 0.0, 0.0, NO_RELEASE, float(boss)]
    here, eng = float(raw[max(0, d - 2):d + 1].mean()) >= NEAR, bool(s["eng"][d])
    k = d - int(CONTACT_S / TICK)
    fresh = eng and here and not s["eng"][max(0, k - int(1.0 / TICK)):k + 1].any()     # nobody fought until CONTACT_S s ago
    h, rel = held(m)
    return [float(here and not eng and not boss), float(fresh and not boss), float(h is not None), rel, float(boss or eng and here)]


# ── the moves ────────────────────────────────────────────────────────────
def ends(m, c, heard_in: float) -> float:
    """s from the decision until a drop-out or an insert is over (0 for every other move)"""
    from . import conductor_net as CN
    if c[0].endswith("stays)"):
        return 0.0
    if c[6] == "stem remix":
        return max(0.0, float(((c[2].get("layers") or [{}])[0]).get("t1", c[4])) - CN.DEC)
    if c[6] == "insert":
        from .join_ear import span
        a, d = span(c[1], c[4])
        return max(0.0, a + d - CN.DEC)
    return 0.0


def bassless(P, starts, dec: float = 10.0, span_s: float = 14.0):
    """What is heard, not the label: P (B, F, 80) power of the rendered moves, starts (B,) the s each one begins -> (B,) seconds in
    which the bass and kick band lies SAG_DB under its own usual level (the 10 s before the decision), from the move's first sound on."""
    import torch
    from .gpu_render import FPS, _bands
    lo = _bands()[0].float().to(P.device)
    per = int(round(FPS * 0.25))                            # quarter seconds; a second's own mean, so the gaps between kicks don't count
    n = P.shape[1] // per
    x = (P[:, :n * per].float() @ lo).view(len(P), n, per).mean(-1)
    x = torch.nn.functional.avg_pool1d(torch.nn.functional.pad(x[:, None], (1, 2), mode="replicate"), 4, 1)[:, 0]
    db = 10 * torch.log10(x + 1e-9)
    t = (torch.arange(n, device=P.device) + 0.5) * per / FPS
    a = torch.as_tensor(starts, device=P.device, dtype=torch.float32)[:, None]
    past = t < dec - 0.5
    usual = torch.quantile(db[:, past], 0.6, dim=1, keepdim=True)
    on = (t[None] >= a - 0.25) & (t[None] < a + span_s) & (t[None] < P.shape[1] / FPS - 0.5)
    return ((db < usual - SAG_DB) & on).float().sum(1) * per / FPS


def low(P, rows, to) -> np.ndarray:
    """bassless() of every move that changes the sound; rows: the moves, to: which timeline of P each one is"""
    import torch
    from .join_ear import span
    pair, at = {}, []
    for j, c in enumerate(rows):
        if c[6] in ("keep", "layer") or c[0].endswith("stays)"):
            continue
        a = float(((c[2].get("layers") or [{}])[0]).get("t0", c[4])) if c[6] == "stem remix" else span(c[1], c[4])[0]
        at.append((j, pair.setdefault((to[j], round(a, 3)), len(pair))))
    out, ps = np.zeros(len(rows), np.float32), list(pair)
    if ps:
        v = torch.cat([bassless(P[torch.tensor([p[0] for p in ps[q:q + 96]], device=P.device)], [p[1] for p in ps[q:q + 96]])
                       for q in range(0, len(ps), 96)]).cpu().numpy()
        out[[j for j, _ in at]] = v[[k for _, k in at]]
    return out


# ── the points (feedback.active_points) ──────────────────────────────────
_ANSWERS = ("a major moment gets a real move", "a medium moment gets a quick insert or layer", "a first horde after calm: build, then drop",
            "a crowd +/-8 gets a short remix", "a boss may remix briefly, at boss intensity")
_STILL_LOSE = ("moves and ducks follow the bar", "no layer on top of the last one", "no stem cut where the song drops that part itself")


def view(v, f, T, n: int) -> None:
    """what the points below ask about, on feedback._V (f: its flags by name; T[..., n:]: KIND)"""
    v.wait, v.contact, v.held_now, v.in_fight = (f[k] > 0.5 for k in ("wait", "contact", "held_now", "in_fight"))
    v.release_s = f["release_s"]
    v.end_s, v.low_s = T[..., n], T[..., n + 1]
    v.dropout = v.stems & ~v.rest | v.ins_calm
    v.on_release = v.dropout & v.held_now & (np.abs(v.end_s - v.release_s) <= LAND_S)
    g, big = v.g, v.g["big"] | v.g["coming"]
    fits = np.where(v.boss, v.at_peak, np.where(v.horde, v.now >= 4, np.where(big, v.now >= 4, np.where(v.lull, v.now < 3, v.now >= 3))))
    v.fits_now = fits & ~v.wrong & ~v.held_now & ~g["hurt"]


def wrap(nm: str, fn):
    """Any point under REAL_FIGHT: a drop-out wins nothing unless something holds the player (and is not marked down for the crowd
    then); a big moment that finds fitting music playing is answered by leaving it alone or by a hit on top."""
    def one(v):
        when, win, lose = fn(v)
        win = np.where(v.dropout & ~v.held_now, 0, win)
        if nm not in _STILL_LOSE:
            lose = np.where(v.dropout & v.held_now, 0, lose)
        if nm in _ANSWERS:
            ok = v.fits_now & (v.keep | v.lk["hit"] | v.lk["big hit"])
            win, lose = np.where(ok, np.maximum(win, 1.0), win), np.where(ok, 0, lose)
        return when, win, lose
    return one


def _drop(v):
    good = np.where(v.on_release, 1.0, np.where(v.end_s < v.release_s, 0.4, 0.2))
    return v.held_now | v.dropout.any(1, keepdims=True), v.dropout * v.held_now * good, v.dropout & ~v.held_now


def _wait(v):
    mid = (v.now == 2) | (v.now == 3)
    to = v.music & ((v.land == 2) | (v.land == 3))
    return v.wait & ~v.held_now & ~v.hub, np.maximum(to & v.inside & ~mid, 0.5 * (v.keep & mid)), \
        np.maximum((v.music & (v.land >= 4) | v.ins_hot | v.lk["big hit"]) * 1.0, 0.3 * (v.keep & (v.now >= 4)))


def _contact(v):
    return v.contact & (v.now < 4) & ~v.held_now, v.music & v.inside & (v.land >= 4) & (v.after <= 2 * getattr(v, "bar_l", v.bar_s) + 0.3) | v.ins_hot, \
        v.music & (v.land >= 0) & (v.land < 3) | v.rest


def _low(v):
    return v.in_fight & ~v.held_now, np.zeros_like(v.music), (v.inside | v.insert | v.stems & ~v.rest) * np.clip((v.low_s - SAG_FREE_S) / 2.0, 0.0, 1.0)


POINTS = [
    ("a drop-out shows what holds the player", "2026-12-25 listening round 1: one-bar drop-outs with no reason in most clips; the best "
     "moment of all was 'caught, the music dips, and drops exactly on the rescue' - only while grabbed, thrown or down, best when it ends "
     "with the release", _drop, 3.0, 1.0),
    ("enemies near and no fight yet: medium", "2026-12-25 interview: 'medium, drop on contact'", _wait, 1.5, 2.0),
    ("the first blow gets the drop", "2026-12-25 interview: 'medium, drop on contact'", _contact, 2.0, 1.5),
    ("no blend without bass in a fight", "2026-12-25 round 2: 'peak' on paper with no bass for seconds is heard as calm; leading into "
     "another song may take it out", _low, 0.0, 3.0),
]


def react(RX, ent_l, moms, cands, fits):
    """The reaction credits (conductor_net, W_REACT) by the same three answers. ent_l: [(real moment, event)]"""
    n_drop = n_keep = 0
    for i, (r, ev) in enumerate(ent_l):
        m = moms[r]
        h = held(m)[0] is not None
        for a, c in enumerate(cands[r]):
            if a and RX[i, a] > 0 and not h and (c[6] == "stem remix" or c[6] == "insert" and c[0].rsplit(" ", 1)[-1] in ("explore", "bridge", "build")):
                RX[i, a] = 0.0
                n_drop += 1
        if RX[i, 0] < 0 and not h and fits(m, ev):
            RX[i, 0] = 0.0
            n_keep += 1
    return n_drop, n_keep
