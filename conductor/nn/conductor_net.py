"""Conductor net (v3): the one shipped model scores every candidate move at a decision point -
  keep, the live stem remixes (drops to drums + bass), and song changes to another library song/section joined by
  a cut, a 2 s / 6 s crossfade, a 2/4-bar tease (the new song's drums creep in) then a hard cut on its drop, or a
  2-bar sprinkle (bits of the new song's top on the downbeats) then a hard cut on its drop.

Inputs per candidate are what the app can compute at runtime: the game timeline, the move's action encoding, the
rendered loudness/band features of the result (library spectrograms), and how well the two songs match (tempo,
key, timbre). The per-tick layout is the trainer data's (decisions.pt), so held-out rated moments gate it directly.

Self-training: replay recorded missions -> a decision every 2 s, with the real timeline that was playing (song
changes and section jumps included) -> propose candidates -> GPU render -> teachers score -> the net learns.
Teachers (training only): the judge (your ratings), MERT intensity maps of every song vs what the game calls for,
SeamNet on crossfades only (it was trained to spot any join, so it is blind to good hard cuts). Rated training
moments anchor the net. Only models/conductor_net.pt ships.

  python -m conductor.nn.conductor_net maps                      MERT intensity map of every song (once)
  python -m conductor.nn.conductor_net run [n_rec|all] [songs] [steps] [copies] [every_s]
"""
from __future__ import annotations

import glob
import json
import os
import pickle
import random
import shutil
import sys
import time

import numpy as np

from .seam import HERE, MEL_DIR, W as SW, J as SJ
from .decisions import DATA, TMAX, TICK, _action, _game, _fit, net as judge_net
from . import gpu_render as G
from . import selftrain as ST

MODEL = os.path.join(HERE, "models", "conductor_net.pt")
REPORT = os.path.join(HERE, "cache", "nn", "conductor_net_report.json")
LEVELS = os.path.join(HERE, "cache", "nn", "level_maps.pt")          # MERT intensity per song second (teacher)
PROFILES = os.path.join(HERE, "cache", "nn", "song_profiles.pt")     # timbre + loudness per song (shippable)
DENSE = os.path.join(HERE, "cache", "nn", "dense_moments.pkl")
DEC = 10.0                                    # decision time inside the strip
from .gpu_routes import JOIN_LABELS as JOINS   # 2026-12-09: the live styles (was 6 crude cut/xfade/tease joins)
PCS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
NE = 6                                        # song-match features: change, tempo gap, key gap, timbre sim, known,
                                              # + 2026-12-10: how due a song change is (song time vs the song's length)
SONG_LEEWAY = 15.0                            # 2026-12-10 user: one song plays about its own length (+-15 s to find
DUE_NONE = -2.0                               # the right blend spot); due feature for clips with no song history
COOLDOWN = 8.0                                # s: no second move right after one
N_JUMP = 6                                    # the song's own jump points offered per decision
N_LEAD = 2                                    # ...and moves into its own build-up / bridge
JUMPS = (("jump point", N_JUMP), ("own build/bridge", N_LEAD))
# 2026-12-10 user: DJ mixing / AI blends inside the song too (to its big moment, a calmer part, a loop of this part)
IN_JOINS = ("AI blend", "DJ swap on the drop", "beat-mixed, basses swap", "2-bar blend")
from .gpu_routes import RISERS
if RISERS:                                    # 2026-12-12 (opt-in, see gpu_routes): the trainer's riser / drum-fill lead-ins
    IN_JOINS = IN_JOINS + ("riser build",)
# 2026-12-12 user: a song only ever changed once it had played its whole length. Now a big game moment (a surge or a
# clear) may change it after this many seconds (0 = off: the old rule). Nothing big happening: full length as before.
EARLY_S = float(os.environ.get("CONDUCTOR_EARLY_CHANGE", "0") or 0)
IN_TAGS = ("hot", "calm", "loop")
IN_LABELS = tuple("in-song " + j for j in IN_JOINS)
MIN_SONG_S = 120.0                            # a song plays at least this long before a change...
LULL = 1.0                                    # ...and only when the last 8 s of the game sat at or below this level
SURGE = 1.5                                   # crowd-level jump (0 cleared .. 3 full crowd, boss 4) that opens a change
SONG_CHANGE = set(JOINS)                     # join labels that leave the current song
XFADES = {"1-bar blend", "2-bar blend", "beat-mixed, basses swap", "AI blend", "Darktide-style"}   # crossfade joins
if RISERS:
    XFADES = XFADES | {"riser build"}


def move_belongs(m) -> bool:
    """Does the game call for a musical move at this decision? Darktide's own score changes state here (its
    hand-authored transition timing), or a crowd surges in (+9 enemies within 4 s). Otherwise leave the music alone."""
    from .decisions import TICK
    g, d = m["game"], int(DEC / TICK)
    a, b = d - int(2 / TICK), d + int(2 / TICK)
    st, has = g[a:b + 1, :5].argmax(1), g[a:b + 1, :5].sum(1) > 0
    if has.all() and len(set(st.tolist())) > 1:
        return True
    return bool(g[d:d + int(4 / TICK), 10].max() - g[d - int(4 / TICK):d, 10].mean() >= 0.3)


# ── songs: tempo, key, timbre, drops ─────────────────────────────────────────
_META: dict = {}


_SEEN: dict = {"stamp": None, "t": -1e9}                 # which song data _META was read from (song_prep.stamp)


def song_profile(m):
    """One song's mean log-mel profile (timbre) and loudness per second, from its (3, 80, T) magnitudes on the GPU."""
    import torch
    fps = int(round(G.FPS))
    pw = (m * m).sum(0)                                                              # (80, T) power of the mix
    n = pw.shape[1] // fps
    loud = 10 * torch.log10(pw.sum(0)[: n * fps].view(n, fps).mean(1) + 1e-9)
    return {"timbre": torch.log(pw + 1e-6).mean(1).cpu(), "loud": loud.cpu()}


def _profiles():
    """song_profile of every song with spectrograms. Cached; songs it doesn't have yet are added."""
    import torch
    out = torch.load(PROFILES, weights_only=False) if os.path.exists(PROFILES) else {}
    new = {p[:-4]: song_profile(torch.from_numpy(np.load(os.path.join(MEL_DIR, p))).cuda().float())
           for p in sorted(os.listdir(MEL_DIR)) if p.endswith(".npy") and p[:-4] not in out}
    if new and not _live():                                    # (the app never waits for a file lock)
        from .song_prep import merge
        out = merge(PROFILES, new)
    return {**out, **new}


def _live() -> bool:
    """In the app or a live-path render (net_director), not training: no teacher has to hear the songs, and playlists
    get processed while it runs."""
    main = getattr(sys.modules.get("__main__"), "__spec__", None)
    return "conductor.net_director" in sys.modules or getattr(main, "name", "") == "conductor.net_director"


def _meta():
    """{song key: what the net knows of it}. Training reads it once and takes only songs whose audio the teachers can
    hear (cache/nn/wav24). Live, the audio isn't needed, and it is read again once song processing has finished."""
    from . import song_prep
    live, stale = _live(), False
    if _META and live and time.monotonic() - _SEEN["t"] >= 2.0:
        _SEEN["t"] = time.monotonic()
        stale = song_prep.stamp() != _SEEN["stamp"]
    if not _META or stale:
        _SEEN["stamp"] = song_prep.stamp()
        if not os.path.isdir(MEL_DIR):                                               # fresh install: no songs yet
            return _META
        if stale:
            from . import gpu_routes as GR
            GR.forget()
        from .wave import WAV_DIR
        have = None if live else {p[:-4] for p in os.listdir(WAV_DIR) if p.endswith(".npy") and not p.endswith(".tmp.npy")}
        prof = _profiles()
        for p in os.listdir(MEL_DIR):
            if not p.endswith(".json") or p[:-5] in _META:
                continue
            m = json.load(open(os.path.join(MEL_DIR, p), encoding="utf-8"))
            k = m["key"]
            if (have is not None and k not in have) or k not in prof or m.get("frames", 0) / G.FPS <= 40:
                continue
            ln = m["frames"] / G.FPS
            secs = [0.0] + [f / G.FPS for f in m.get("sections") or []]
            secs = [s for s in secs if s < ln - 32]
            loud = prof[k]["loud"].numpy()
            drops = [s for s in secs if 4 <= s and int(s) + 4 <= len(loud)
                     and loud[int(s):int(s) + 4].mean() - loud[int(s) - 4:int(s)].mean() > 3.0]   # energy jumps 3 dB+
            pc = PCS.index(m["key_name"]) if m.get("key_name") in PCS else None
            if pc is not None and m.get("mode") == "minor":
                pc = (pc + 3) % 12                                                   # relative major
            t = prof[k]["timbre"]
            _META[k] = {"db": np.array(m.get("downbeats") or [], np.float32) / G.FPS, "sec": secs or [0.0],
                        "drops": drops, "len": ln, "title": m.get("title", ""), "tempo": float(m.get("tempo") or 120.0),
                        "pc": pc, "timbre": ((t - t.mean()) / (t.std() + 1e-6)).numpy()}
        # 2026-12-11 (G5): downbeats from the player's beat grid (gpu_routes.struct = the Track's), not the mel-frame
        # rounded ones - those sat >30 ms off for a quarter of the songs, so blends / song changes switched off-beat
        from . import gpu_routes as GR
        if os.path.exists(GR.STRUCT):
            for k, st in GR.struct().items():
                if k in _META and len(st["db"]):
                    _META[k]["db"] = np.asarray(st["db"], np.float32)
    return _META


def match(ka, kb):
    """Song-match features for a move from song ka to song kb (None/same = no change)."""
    meta = _meta()
    if kb is None or kb == ka:
        return [0.0, 0.0, 0.0, 1.0, 1.0]
    a, b = meta.get(ka), meta.get(kb)
    if a is None or b is None:
        return [1.0, 0.0, 0.0, 0.0, 0.0]
    r = np.log2(max(b["tempo"], 1.0) / max(a["tempo"], 1.0))
    tg = float(min(abs(r + k) for k in (-1, 0, 1)))                                 # half/double time counts as close
    if a["pc"] is None or b["pc"] is None:
        kg = 0.5
    else:
        d = abs((a["pc"] * 7) % 12 - (b["pc"] * 7) % 12)
        kg = min(d, 12 - d) / 6.0                                                    # circle-of-fifths distance
    ts = float((a["timbre"] * b["timbre"]).mean())
    return [1.0, tg, kg, ts, 1.0]


# ── moments: a decision every few seconds, with the real timeline that was playing ──────────────────────────
def dense_moments(miss, every_s: float = 2.0):
    """Every every_s seconds of each replayed mission where a song is playing: the game strip and the timeline
    that played before the decision (song changes and section jumps are rendered, not skipped)."""
    from ..moments import _strip, PRE_S, POST_S, STEP
    sig = (every_s, [(n, len(r)) for n, r in miss], "song_s")
    if os.path.exists(DENSE):
        s_, out = pickle.load(open(DENSE, "rb"))
        if s_ == sig:
            return out
    a, b = int(PRE_S / STEP), int(POST_S / STEP)
    meta = _meta()
    out = []
    for name, rows in miss:
        since, run0 = [], 0                                   # row where the current song started playing
        for j, q in enumerate(rows):
            if j == 0 or q["key"] != rows[j - 1]["key"]:
                run0 = j
            since.append(rows[run0]["t"])
        for i in range(a + 1, len(rows) - b - 1, max(1, int(round(every_s / STEP)))):
            r = rows[i]
            if r["key"] is None or r["pos"] is None or r["key"] not in meta:
                continue
            t0 = r["t"] - PRE_S
            segs, run = [], None
            for j in range(i - a, i + 1):
                q = rows[j]
                if q["key"] is None or q["pos"] is None or q["key"] not in meta:
                    run = None
                    continue
                ct = q["t"] - t0
                if run is not None and q["key"] == run["key"] and abs((q["pos"] - ct) - (run["at"] - run["t0"])) < 0.5:
                    run["t1"] = ct + STEP
                else:
                    run = {"key": q["key"], "t0": ct, "t1": ct + STEP, "at": float(q["pos"])}
                    segs.append(run)
            cur = segs[-1]
            strip = _strip(rows, i, [])
            out.append({"game": _game(strip, TMAX), "T": min(TMAX, len(strip["t"])), "key": cur["key"],
                        "pre": [dict(s) for s in segs[:-1]], "cur": {"key": cur["key"], "t0": cur["t0"], "at": cur["at"]},
                        "pdec": cur["at"] + (DEC - cur["t0"]), "src": f"{name}@{r['t']:.0f}", "rid": len(out), "song_s": float(r["t"] - since[i]),
                        "changes": len(segs) - 1})
    pickle.dump((sig, out), open(DENSE, "wb"))
    return out


# 2026-12-11 user: "reward the reaction stuff with anything to do with the DJ mixing - breakdowns, removing drums ...
# take parts of the same song and play around with them". Stem moves on the bar grid: a stem drops out exactly on a
# downbeat and slams back on the downbeat L bars later. Opt-in (CONDUCTOR_DJ_STEMS=1) until the live player can move
# drums on their own (it mixes top vs drums+bass today).
DJ_STEMS = os.environ.get("CONDUCTOR_DJ_STEMS", "0") == "1"
DJ_KINDS = (("drums out", ("drums",)), ("melody only", ("drums", "bass")), ("beat only", ("top",)),
            ("drums build", ("top", "bass")))
DJ_LAYER = {"drums out": "drums out (pulled back)", "melody only": "melody only (pulled back)",   # names the judge's
            "beat only": "drums + bass only", "drums build": "drums build"}                        # layer encoding knows
RCACHE = os.path.join(HERE, "cache", "nn", "rcache")
RCACHE_V = 1
STEP_PATIENCE = int(os.environ.get("CONDUCTOR_STEP_PATIENCE", "3"))   # checks (200 steps each) with no real gain
MIN_GAIN = float(os.environ.get("CONDUCTOR_MIN_GAIN", "0.01"))          # "real" = unseen loss 1% lower
MIN_STEPS = int(os.environ.get("CONDUCTOR_MIN_STEPS", "600"))
STOP_FILE = os.path.join(HERE, "cache", "nn", "STOP_TRAINING")   # touch it: training ends, evaluation runs
RCACHE_KEEP = int(os.environ.get("CONDUCTOR_RCACHE_KEEP", "3"))
DJ_BARS = (1, 2, 4)                       # 2026-12-11 move catalogue: drums-out runs median 1.5 bars, p75 4.4
N_DJ = len(DJ_KINDS) * len(DJ_BARS) if DJ_STEMS else 0


def dj_stems(meta_k, p):
    """N_DJ (name, route, t0, gains): each kind x length, on the current song's downbeats.
    Song without a grid -> 2 s bars from now (still offered, so every moment has the same candidate count)."""
    db = np.asarray(meta_k["db"], float) if meta_k is not None and len(meta_k["db"]) else np.zeros(0)
    nxt = db[db >= p + 0.05]
    out = []
    for kind, off in DJ_KINDS:
        for L in DJ_BARS:
            if len(nxt) > L:
                t0, t1 = DEC + nxt[0] - p, DEC + nxt[L] - p
            else:
                t0, t1 = DEC + 0.5, DEC + 0.5 + 2.0 * L
            g = {s: [(-1.0, 1.0), (t0 - 0.03, 1.0), (t0 + 0.02, 0.0), (t1 - 0.02, 0.0), (t1 + 0.01, 1.0), (1e4, 1.0)]
                 for s in off}
            route = {"kind": "stems_follow", "layers": [{"name": DJ_LAYER[kind], "t0": t0, "t1": t1}]}
            out.append((f"dj: {kind} {L} bars", route, t0, g))
    return out


def _next_db(meta_k, p, min_ahead=0.0, within=4.0):
    """Clip offset (from DEC) of the current song's first downbeat at least min_ahead s after song position p."""
    if meta_k is not None and len(meta_k["db"]):
        nxt = meta_k["db"][meta_k["db"] >= p + min_ahead]
        if len(nxt) and nxt[0] - p < min_ahead + within:
            return float(nxt[0] - p)
    return min_ahead


def past_level(m, s: float = 8.0) -> float:
    """The game's intensity over the s seconds before the decision (past only, as live): the crowd level, boss = 4."""
    c = ST.crowd_curve(m)[max(0, int((DEC - s) / TICK)):int(DEC / TICK)]
    return float(c.mean()) if len(c) else 0.0


def level_shift(m) -> float:
    """How far the crowd level moved: last 4 s minus the (up to 16) s before (+ = up)."""
    c = ST.crowd_curve(m)[max(0, int((DEC - 20) / TICK)):int((DEC - 4) / TICK)]
    return past_level(m, 4.0) - (float(c.mean()) if len(c) else 0.0)


def surge(m) -> bool:
    """The game just jumped up (a horde or boss kicks off): last 4 s well above the 16 s before."""
    return level_shift(m) >= SURGE


def song_due(m) -> float:
    """Seconds the current song has played (loops included) past its own length; negative = time left."""
    meta = _meta().get(m["key"])
    return m.get("song_s", 0.0) - meta["len"] if meta is not None else -1e9


def due_feat(m) -> float:
    return float(np.clip(song_due(m) / 60.0, -2.0, 2.0))


def part_ends(m) -> bool:
    """The song part playing now ends within 8 s and the next one is a different part (a natural exit point)."""
    from . import gpu_routes as GR
    st = GR.struct().get(m["key"])
    cur = GR.part_at(st, m["pdec"]) if st else None
    return bool(cur and cur[1] - m["pdec"] <= 8.0 and not GR.same_part(cur, GR.part_at(st, cur[1] + 0.05)))


def boss_now(m) -> bool:
    """A boss is up at the decision (the last second, past only)."""
    if m.get("boss"):                                            # live: the game's own word, without the state's lag
        return True
    g = m["game"][max(0, int((DEC - 1.0) / TICK)):int(DEC / TICK) + 1]
    return len(g) > 0 and bool(g[-1, 3] > 0.5 or g[-1, 8] > 0.5)


def fight_on(m) -> bool:
    """The middle of a fight, going by the crowd level of the last 2 s (a boss has its own rules)."""
    return past_level(m, 2.0) >= 1.8


def needs_peak(m) -> bool:
    """A boss is up and the music isn't in one of the song's peak parts (or leaves it within 2 s)."""
    from . import gpu_routes as GR
    return boss_now(m) and not (GR.at_peak(m["key"], m["pdec"]) and GR.at_peak(m["key"], m["pdec"] + 2.0))


def misfit(m):
    """"hot" / "calm": the kind of music the game needs now and this song has nowhere in it; None = it can deal with it.
    hot: a real crowd for 4 s (or a boss). calm: nothing much for 10 s, and the song has had its 45 s."""
    from . import gpu_routes as GR
    if not GR.FIT or m["key"] not in GR.struct():
        return None
    if (boss_now(m) or past_level(m, 4.0) >= 2.0) and not GR.parts(m["key"], True):
        return "hot"
    if past_level(m, 10.0) <= LULL and m.get("song_s", 0.0) >= 45.0 and not GR.parts(m["key"], False):
        return "calm"
    return None


def may_change(m) -> bool:
    """When a song change is allowed. 2026-12-10 user: one song plays about as long as the song itself - once it has
    played its own length (-15 s), change at the next good opportunity (a lull, a part ending, a surge); 15 s past
    it, any time. Before that only a real surge (after MIN_SONG_S) or the song running out allow a change.
    Otherwise the net reacts inside the current song (jumps, stem remixes, its own builds/bridges)."""
    from . import gpu_routes as GR
    meta = _meta().get(m["key"])
    if meta is not None and m["pdec"] > meta["len"] - GR.END_S:
        return True
    due = song_due(m)
    if due >= SONG_LEEWAY:
        return True
    if due >= -SONG_LEEWAY and (past_level(m) <= LULL or part_ends(m) or surge(m)):
        return True
    if GR.BOSS and needs_peak(m):                              # a boss and no peak playing: its own music may come in
        return True
    if misfit(m):                                              # nothing in this song fits what's going on
        return True
    if EARLY_S and m.get("song_s", 0.0) >= EARLY_S and abs(level_shift(m)) >= SURGE:
        return True
    return surge(m) and m.get("song_s", 0.0) >= MIN_SONG_S


def candidates(m, k_songs: int, rng, pool=None):
    """[(name, segments, route, seams, change_t, b_key, join)] - keep + 20 drops + k_songs x len(JOINS) changes."""
    meta = _meta()
    pre, cur = [dict(s) for s in m["pre"]], m["cur"]
    out = []
    for (route, gains), name in zip(ST._routes(), ST.ACTIONS):
        ct = DEC if route["kind"] == "keep" else float(route["layers"][0]["t0"])
        out.append((name, pre + [dict(cur, t1=1e4, gains=gains)], route, [0.0, ct], ct, None,
                    "keep" if route["kind"] == "keep" else "stem remix"))
    ma, p = meta.get(m["key"]), m["pdec"]
    tj = DEC + _next_db(ma, p)
    if DJ_STEMS:                                  # 2026-12-11 user: react by playing with the song's own parts
        out += [(nm, pre + [dict(cur, t1=1e4, gains=g)], route, [0.0, t0], t0, None, "stem remix")
                for nm, route, t0, g in dj_stems(ma, p)]
    from . import stem_room as SR                 # 2026-12-12 user: no cut where the song is ducking its own stems
    if SR.ON:
        for i, c in enumerate(out):
            if c[6] == "stem remix" and (why := SR.move_clash(m["key"], p, c[1][-1]["gains"], DEC)):
                out[i] = (f"{c[0]} ({'nothing left to hear' if why == 'hole' else 'the song does it itself'}, stays)",
                          pre + [dict(cur, t1=1e4)], {"kind": "keep", "steps": [], "layers": []}, [0.0, DEC], DEC, None, c[6])
    # 2026-12-09 user: react inside the current song - but only through the song's real jump points (near-seamless,
    # on phrase lines, alike-sounding sections) and its own build-ups / bridges, as the live director does.
    from . import gpu_routes as GR
    boss = GR.BOSS and boss_now(m)
    fight = GR.FIGHT and not boss and fight_on(m)           # every landing is an intense part; builds are for lulls
    for name, segs, ct, lab in GR.in_song(cur, m["key"], p, tj, N_JUMP, N_LEAD, rng, boss=boss,
                                           fight=fight and bool(GR.parts(m["key"], True))):
        route = {"kind": "cutmix", "steps": [1], "layers": [{"name": "blend", "t0": ct - 0.3, "t1": ct + 0.3}]}             if lab == "jump point" else _route_of("xfade2", "direct", tj, tj)
        if GR.SEAMLESS and lab == "own build/bridge" and "[" in name:
            route = _route_of(name.split("[", 1)[1].split("]", 1)[0], "lead", tj, ct)
        out.append((name, pre + segs, route, [0.0, ct], ct, m["key"], lab))
    # 2026-12-10 user: "the DJ mixing and AI blend should happen constantly throughout a song ... a burster explodes,
    # I want to hear that big moment in a song blend in". The same learned joins as song changes, inside the song:
    # to its big moment (hot), to a calmer part (calm), and back to the start of the part playing now (loop).
    if m["key"] in GR.struct():
        st_ = GR.struct()[m["key"]]
        cur_part = GR.part_at(st_, p)
        tgts = [("hot", GR.landing(m["key"], rng, up=True)), ("calm", GR.landing(m["key"], rng, up=False)),
                ("loop", float(cur_part[0]) if cur_part and p - cur_part[0] >= 8.0 else GR.landing(m["key"], rng))]
        if boss:
            tgts = [(tag, GR.peak_landing(m["key"], rng, p)) for tag, _ in tgts]
        hot_ = fight and GR.fight_landing(m["key"], rng, p) is not None
        if hot_:
            tgts = [("hot", GR.fight_landing(m["key"], rng, p)) for _ in tgts]
        if GR.SEAMLESS:                                        # of the parts that fit, one whose beat locks to this one
            far = lambda t: t if t is not None and abs(t - p) >= 6.0 else None
            draw = {tag: (lambda up=up: far(GR.peak_landing(m["key"], rng, p) if boss else GR.landing(m["key"], rng, up=up)))
                    for tag, up in (("hot", True), ("calm", False), ("loop", None))}
            if hot_:
                draw["hot"] = lambda: GR.fight_landing(m["key"], rng, p)
            pA = p + (tj - DEC) * cur.get("rate", 1.0)
            tgts = [(tag, t if t is not None and far(t) is not None and not boss and tag == "loop" and
                     GR.locks8(m["key"], pA, m["key"], t)
                     else GR.locking(m["key"], pA, m["key"], draw[tag]) or t) for tag, t in tgts]
        for tag, t_in in tgts:
            if not boss and (t_in is None or abs(t_in - p) < 6.0):
                t_in = GR.fight_landing(m["key"], rng, p) if hot_ else GR.landing(m["key"], rng)
            for label in IN_JOINS:
                style, entry = GR.JOIN_SET[label]
                if GR.SEAMLESS and entry == "direct":              # no 2-bar hops to another part: an AI blend
                    style, entry = "layer*", "lead"
                t_e = GR.entry(m["key"], t_in) if entry == "direct" else t_in
                j = GR.join(cur, m["key"], m["key"], t_e, tj, style, entry, rng) if t_in is not None else None
                if j is None and t_in is not None:
                    j = GR.join(cur, m["key"], m["key"], t_e, tj, *(("layer*", "lead") if GR.SEAMLESS
                                                                    else ("xfade2", "direct")), rng)
                if GR.SEAMLESS and j is not None and j[1] - tj > 19.9:   # longer than the player builds: it would
                    j = None                                              # play a plain short fade instead
                if j is None:
                    out.append((f"in-song {label} ({tag}: none here, stays)", pre + [dict(cur, t1=1e4)],
                                {"kind": "keep", "steps": [], "layers": []}, [0.0, DEC], DEC, None, "in-song " + label))
                    continue
                role = GR.role_at(st_, t_in)
                out.append((f"in-song {label} [{j[2]}] {tag} -> @{t_in:.0f}s {role}", pre + j[0],
                            dict(_route_of(j[2], "lead" if GR.is_lead(j[2]) else entry, tj, j[1]), steps=[]), [0.0, j[1]], j[1], m["key"],
                            "in-song " + label))
    else:
        for tag in ("hot", "calm", "loop"):
            for label in IN_JOINS:
                out.append((f"in-song {label} ({tag}: none here, stays)", pre + [dict(cur, t1=1e4)],
                            {"kind": "keep", "steps": [], "layers": []}, [0.0, DEC], DEC, None, "in-song " + label))
    # 2026-12-09 (plan M2): song changes use the live transition styles (gpu_routes): blends on the bar, echo out,
    # Darktide's rules, punch, the DJ bass swap and DJ swap through the new song's build into its drop, and the
    # layered AI blends with hooks. Same labels as the live log.
    from . import gpu_routes as GR
    pool = [k for k in (meta if pool is None else pool) if k in meta and k != m["key"] and k in GR.struct()]   # live: the playlist
    if boss:
        pool = [k for k in pool if GR.boss_song(k)] or [k for k in pool if GR.peaks(k)] or pool
        pool = pool * (1 + (k_songs - 1) // max(1, len(pool)))     # a short list: the same songs, other peaks
    need = None if boss else misfit(m)                          # this song can't do it: only songs that can, at that part
    if need:
        fits_ = [k for k in pool if GR.parts(k, need == "hot")]
        need = need if fits_ else None
        if need:
            pool = fits_ * (1 + (k_songs - 1) // len(fits_))
    if fight and not need:                                      # a new song in a fight: one with an intense part, there
        hots = [k for k in pool if GR.parts(k, True)]
        need, pool = ("hot", hots) if len(hots) >= k_songs else (None, pool)
    land_in = (lambda k: GR.peak_landing(k, rng)) if boss else (lambda k: GR.fight_landing(k, rng)) if fight and need == "hot" else (lambda k: GR.fit_landing(k, rng, need == "hot")) if need else \
        (lambda k: GR.landing(k, rng))
    hurry = boss or surge(m)
    songs = rng.sample(pool, min(k_songs * (4 if GR.SEAMLESS else 1), len(pool)))
    if GR.SEAMLESS and len(songs) > k_songs and m["key"] in GR.struct():   # half the slots: songs whose beat can lock to
        ta_ = p + (tj - DEC) * cur.get("rate", 1.0)                         # this one here, when there are any
        fit = [k for k in songs if (t_ := GR.locking(m["key"], ta_, k, lambda: land_in(k), 4)) is not None
               and GR.locks8(m["key"], ta_, k, t_)][:(k_songs + 1) // 2]
        songs = (fit + [k for k in songs if k not in fit])[:k_songs]
    for kb in songs:
        draw_b = lambda: land_in(kb)
        t_in = GR.locking(m["key"], p + (tj - DEC) * cur.get("rate", 1.0), kb, draw_b) if GR.SEAMLESS else draw_b()
        if t_in is None:
            t_in = float(rng.choice(meta[kb]["sec"]))
        title = meta[kb]["title"][:36]
        t_e = t_in if boss or need else GR.entry(kb, t_in)               # direct joins arrive through its build / bridge
        for label in GR.JOIN_SET:
            style, entry = GR.JOIN_SET[label]
            if GR.SEAMLESS and entry == "direct":                # 2026-12-12 user: "it still sometimes changes songs without
                style, entry = "layer*", "lead"                  # any blending and mixing" (punch in, echo out, game-style)
                if hurry and label in ("punch in", "1-bar blend"):   # a boss or a horde kicking off: 4 bars, still a blend
                    style = rng.choice(("rhyfirst4", "basscarry4", "drumbridge4"))
            j = GR.join(cur, m["key"], kb, t_e if entry == "direct" else t_in, tj, style, entry, rng)                 if m["key"] in GR.struct() else None
            if j is None and GR.SEAMLESS and m["key"] in GR.struct():   # beats can't lock: a long hand-over instead
                j = GR.join(cur, m["key"], kb, t_in, tj, "layer*", "lead", rng)
            if GR.SEAMLESS and j is not None and j[1] - tj > 19.9:   # longer than the player builds
                j = None
            if j is None:                                        # can't be built here: its slot plays a 1-bar blend
                j = GR.join(cur, m["key"], kb, *((t_in, tj, "rhyfirst4", "lead") if GR.SEAMLESS else (t_e, tj, "xfade1", "direct")),
                            rng) if m["key"] in GR.struct() else None
            if j is None and GR.SEAMLESS:                        # no blend can be built: not offered (never a hard cut)
                out.append((f"{label} (no blend into {title}, stays)", pre + [dict(cur, t1=1e4)],
                            {"kind": "keep", "steps": [], "layers": []}, [0.0, DEC], DEC, None, label))
                continue
            if j is None:
                segs, land, used = pre + [dict(cur, t1=tj), {"key": kb, "t0": tj, "t1": 1e4, "at": t_in}], tj, "cut"
            else:
                segs, land, used = j[0], j[1], j[2]
                segs = pre + segs
            out.append((f"{label} [{used}] -> {title} @{t_in:.0f}s", segs,
                        _route_of(used, "lead" if GR.is_lead(used) else entry, tj, land),
                        [0.0, land], land, kb, label))
    return out


def _route_of(style: str, entry: str, tj: float, land: float) -> dict:
    """The move as the judge's action encoding sees it (decisions._action: layers + kind)."""
    layers = [{"name": "blend", "t0": tj, "t1": max(land, tj + 0.5)}]
    if style == "echo":
        layers = [{"name": "echo out", "t0": tj, "t1": tj + 2.0}]
    if style in ("strip2", "strip4", "fill1"):
        layers.append({"name": "fill" if style == "fill1" else "riser", "t0": tj, "t1": land})
        return {"kind": "dj", "steps": [1], "layers": layers}
    if entry == "lead" and style in ("mix", "dj", "djverb", "djblend"):
        layers.append({"name": "build", "t0": tj, "t1": land})
    if entry == "lead" and style not in ("mix", "dj", "djverb", "djblend"):
        layers.append({"name": "hook", "t0": tj, "t1": land})
    kind = {"punch": "cutmix", "cut": "cutmix", "game": "live"}.get(style, "learned_long" if entry == "lead" and
                                                                     style not in ("mix", "dj", "djverb", "djblend") else "dj")
    return {"kind": kind, "steps": [1], "layers": layers}


# ── teachers (training only) ─────────────────────────────────────────────────
def _seam_net():
    import torch
    from . import seam as SN
    from .seam_ft import MODEL_FT
    net = SN.build().cuda()
    path = MODEL_FT if os.path.exists(MODEL_FT) else SN.MODEL
    ck = torch.load(path, map_location="cuda", weights_only=False)
    net.load_state_dict(ck["state"] if "state" in ck else ck)
    return net.eval(), os.path.basename(path)


def seam_scores(net, P, ct):
    """SeamNet logit of 'sounds natural' on the 5.9 s window around each change point. P (B,F,80) power."""
    import torch
    F = P.shape[1]
    c = torch.round(torch.as_tensor(ct, device=P.device, dtype=torch.float32) * G.FPS).long()
    idx = (c[:, None] - SJ + torch.arange(SW, device=P.device)[None]).clamp(0, F - 1)
    x = P.gather(1, idx[..., None].expand(-1, -1, P.shape[2])).transpose(1, 2)
    x = torch.log(x + 1e-4)
    x = x - x.mean(dim=(1, 2), keepdim=True)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(x[:, None])
    out = out[0] if isinstance(out, (tuple, list)) else out
    return out.float().reshape(len(ct))


def level_maps(dash=None, batch: int = 32):
    """MERT intensity teacher over every library song, 4 s windows every 1 s, for the full mix and for drums + bass
    only: {key: (2, n) fp16}. Built once (training-only teacher); candidates look their level up from it."""
    import torch
    if os.path.exists(LEVELS):
        return torch.load(LEVELS, weights_only=False)
    from . import wave as Wv
    from .mert import load
    from .state_teacher import load_teacher
    from .gpu import release
    mert, clf = load(), load_teacher()
    C = clf[-1].out_features
    keys = sorted(_meta())
    n, h = int(4.0 * Wv.SR), Wv.SR
    out, t0 = {}, time.time()
    if dash:
        dash.phase("song intensity maps", total=len(keys), unit="songs", detail="MERT hears every song once (mix and drums+bass)")
    for i, k in enumerate(keys):
        w = Wv.song(k).float()
        rows = []
        for y in (w.sum(0), w[0] + w[1]):
            if len(y) < n:
                y = torch.nn.functional.pad(y, (0, n - len(y)))
            wins = y.unfold(0, n, h)
            lv = []
            for b in range(0, len(wins), batch):
                x = wins[b:b + batch]
                x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-7)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    hs = mert(x.half(), output_hidden_states=True).hidden_states
                    E = torch.cat([hs[3].float().mean(1), hs[12].float().mean(1)], -1)
                    P = torch.softmax(clf(E.float()), 1)
                lv.append((P * torch.arange(C, device="cuda")).sum(1))
            rows.append(torch.cat(lv))
        out[k] = torch.stack(rows).half().cpu()
        if dash:
            dash.step(i + 1, **{"songs/min": round((i + 1) / max(time.time() - t0, 1e-6) * 60, 1)})
        if i % 50 == 0:
            print(f"{i}/{len(keys)} songs, {time.time() - t0:.0f}s", flush=True)
    del mert, clf
    release(Wv)
    torch.save(out, LEVELS)
    return out


def cand_levels(cands, maps, chunk: int = 4096):
    """Intensity the teacher hears in the 8 s after the decision, looked up from the song maps along each candidate's
    timeline (whichever song is audible, mix or drums + bass depending on the top stem's gain)."""
    import torch
    keys = sorted({s["key"] for c in cands for s in c})
    bank = torch.cat([maps[k].float() for k in keys], -1).cuda()                     # (2, sum)
    lens = [maps[k].shape[-1] for k in keys]
    offs = dict(zip(keys, np.cumsum([0] + lens[:-1]).tolist()))
    lens = dict(zip(keys, lens))
    ts = DEC + torch.arange(5, device="cuda", dtype=torch.float32)                  # windows starting DEC..DEC+4
    S = max(len(c) for c in cands)
    K = max([2] + [len((s.get("gains") or {}).get("top") or []) for c in cands for s in c])
    res = []
    for c0 in range(0, len(cands), chunk):
        part = cands[c0:c0 + chunk]
        B = len(part)
        num = np.zeros((B, S, 8), np.float32)
        valid = np.zeros((B, S), bool)
        xs = np.broadcast_to(np.linspace(-1e5, 1e5, K, dtype=np.float32), (B, S, K)).copy()
        ys = np.ones((B, S, K), np.float32)
        for b, c in enumerate(part):
            for si, s in enumerate(c):
                valid[b, si] = True
                num[b, si] = (offs[s["key"]], lens[s["key"]], s["at"], s["t0"], s["t1"], s.get("rate", 1.0),
                              s.get("fade_in", 0.0), s.get("fade_out", 0.0))
                pts = sorted((s.get("gains") or {}).get("top") or [])
                if pts:
                    pts = pts + [pts[-1]] * (K - len(pts))
                    xs[b, si] = np.array([q[0] for q in pts]) + np.arange(K) * 1e-5
                    ys[b, si] = [q[1] for q in pts]
        nm = torch.from_numpy(num).cuda()
        off, T, at, t0, t1, rate, fi, fo = [nm[..., i:i + 1] for i in range(8)]
        idx = torch.floor(at + (ts - t0) * rate)
        live = (ts >= t0 - fi) & (ts < t1 + fo) & (idx >= 0) & (idx < T) & torch.from_numpy(valid).cuda()[..., None]
        env = torch.where(fi > 0, ((ts - (t0 - fi)) / fi.clamp_min(1e-6)).clamp(0, 1), torch.ones_like(idx))
        env = env * torch.where(fo > 0, (((t1 + fo) - ts) / fo.clamp_min(1e-6)).clamp(0, 1), torch.ones_like(idx))
        w = env * live
        gt = G._interp(ts, torch.from_numpy(xs).cuda(), torch.from_numpy(ys).cuda()).clamp(0, 1)   # (B, S, 5)
        gi = (off + idx.clamp_min(0).minimum((T - 1).clamp_min(0))).long()
        lv = gt * bank[0][gi] + (1 - gt) * bank[1][gi]
        res.append(((w * lv).sum((1, 2)) / w.sum((1, 2)).clamp_min(1e-6)).cpu())
    return torch.cat(res).numpy()


# ── the shipped model ────────────────────────────────────────────────────────
def conductor_net(F: int, d: int = 96, drop: float = 0.1, ne: int = NE):
    """Candidate move (game timeline + action + rendered result (TMAX, F), song match (ne,)) -> score."""
    import torch
    import torch.nn as nn

    class ConductorNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(F, d), nn.GELU(), nn.Dropout(drop))
            self.conv = nn.Sequential(nn.Conv1d(d, d, 5, padding=2), nn.GELU(), nn.Conv1d(d, d, 5, padding=2))
            self.pos = nn.Parameter(torch.zeros(1, TMAX, d))
            layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=drop, batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
            self.att = nn.Linear(d, 1)
            self.song = nn.Sequential(nn.Linear(ne, d), nn.GELU(), nn.Linear(d, d))
            self.out = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
            self.move = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))   # "does the game call for a move now?"
            self.stems = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))  # 2026-12-10: live drums/bass/top gains

        def forward(self, x, m, e, both=False, stems=False):
            h = self.inp(x)
            h = h + self.conv(h.transpose(1, 2)).transpose(1, 2) + self.pos
            h = self.tf(h, src_key_padding_mask=~m)
            w = self.att(h).squeeze(-1).masked_fill(~m, -1e4)
            z = (torch.softmax(w, 1)[..., None] * h).sum(1)
            sc = self.out(torch.cat([z, self.song(e)], -1)).squeeze(-1)
            if stems:
                return sc, self.move(z).squeeze(-1), torch.sigmoid(self.stems(z))
            return (sc, self.move(z).squeeze(-1)) if both else sc
    return ConductorNet()


def _rated_match(D):
    """Song-match features of every rated option (from its clip's route: song A -> last step's song B)."""
    ans = json.load(open(os.path.join(HERE, "review", "ab", "answers.json"), encoding="utf-8"))
    by_mid = {}
    for n, a in enumerate(ans):
        if a.get("kind") != "moment":
            continue
        for k, clip in enumerate(a["moment"].get("clips") or []):
            v = (a.get("verdict") or {}).get(str(k))
            jp = os.path.join(HERE, "review", clip)[:-4] + ".json"
            if v in ("good", "close", "bad") and os.path.exists(jp) and os.path.exists(os.path.join(HERE, "review", clip)):
                by_mid.setdefault(a["moment"]["id"] + "|" + str(n), []).append(jp)
    out, seen = [], {}
    for mid in D["moment"]:
        i = seen.get(mid, 0)
        seen[mid] = i + 1
        e = [1.0, 0.0, 0.0, 0.0, 0.0]
        try:
            r = json.load(open(by_mid[mid][i], encoding="utf-8")).get("route") or {}
            ka = G.key_for(r.get("a") or "")
            kb = G.key_for((r.get("steps") or [{}])[-1].get("b") or "") if r.get("steps") else ka
            e = match(ka, kb) if ka else e
        except Exception:
            pass
        out.append(list(e) + [DUE_NONE])
    return np.array(out, np.float32)


def _sample(mo, names, teacher, probs=None):
    """One moment for the dashboard: game timeline, the teachers' reward per move, the net's choice."""
    from .decisions import TICK
    g = mo["game"][: mo["T"]]
    return {"src": mo["src"], "song": _meta().get(mo["key"], {}).get("title", mo["key"]), "t": [round(i * TICK, 1) for i in range(len(g))],
            "crowd": [round(float(v) * 30, 1) for v in g[:, 10]], "intensity": [round(float(v), 2) for v in g[:, 13]],
            "state": [["calm", "fight", "horde", "boss", "rest"][int(np.argmax(r[:5]))] if r[:5].max() > 0 else "" for r in g],
            "actions": list(names), "teacher": [round(float(v), 3) for v in teacher],
            "net": None if probs is None else [round(float(v), 3) for v in probs]}


# ── self-training run ────────────────────────────────────────────────────────
def parsec_running() -> bool:
    """Parsec (client or host) needs the GPU to decode/encode the stream: train politely while it runs."""
    try:
        import psutil
        return any((p.info["name"] or "").lower().startswith("parsecd") for p in psutil.process_iter(["name"]))
    except Exception:
        return False


def parsec_streaming() -> bool:
    """2026-12-10: a Parsec session is LIVE (not just the always-on service): parsecd is using the GPU's video
    decode (client) or encode (host) engine."""
    import subprocess
    ps = ("$ids=(Get-Process parsecd -ErrorAction SilentlyContinue).Id; if(-not $ids){'0';exit}; "
          "$s=(Get-Counter '\\GPU Engine(*)\\Utilization Percentage' -ErrorAction SilentlyContinue).CounterSamples; "
          "$v=0; foreach($i in $ids){ $v += ($s | ? { $_.InstanceName -like \"pid_$($i)_*\" -and "
          "($_.InstanceName -like '*videodecode*' -or $_.InstanceName -like '*videoencode*') } | "
          "Measure-Object CookedValue -Sum).Sum }; [math]::Round($v,2)")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=30,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip().splitlines()
        return float(out[-1]) > 0.5 if out else False
    except Exception:
        return parsec_running()                                   # can't tell: assume a session, stay polite


def run(n_rec=None, k_songs=5, steps=4000, judge_seeds=5, w_level=1.0, w_seam=0.5, gate_frac=0.3, chunk=16, copies=4,
        every_s=2.0, drop=0.2, wd=0.1, w_stay=1.5, target_s=30.0, fold=None, folds=5, w_match=1.0,
        rounds=1, polite=None, headroom=None, duty=1.0, w_run=None, w_loop=None, w_due=None) -> dict:
    import torch
    from .dash import Dash
    from .gpu import release, free_mb
    # 2026-12-10 night pass 2: target weights overridable from the environment (no CLI churn)
    w_run = float(os.environ.get("CONDUCTOR_W_RUN", "0") or 0) if w_run is None else w_run
    w_level = float(os.environ.get("CONDUCTOR_W_LEVEL", w_level))
    w_loop = float(os.environ.get("CONDUCTOR_W_LOOP", "0") or 0) if w_loop is None else w_loop
    w_due = float(os.environ.get("CONDUCTOR_W_DUE", "0") or 0) if w_due is None else w_due
    w_stems = float(os.environ.get("CONDUCTOR_W_STEMS", "0") or 0)
    t_start = time.time()
    live_pol = None                                           # "live": full setup, polite only while streaming
    if polite == "live":
        import threading
        live_pol = [parsec_streaming()]

        def _watch():
            quiet = 0
            while True:
                time.sleep(15)
                on = parsec_streaming()
                quiet = 0 if on else quiet + 1                    # decode use dips to 0 mid-session: full speed
                was, live_pol[0] = live_pol[0], on or (live_pol[0] and quiet < 4)   # only after ~1 min of no stream
                if live_pol[0] and not was:
                    print(time.strftime("%H:%M:%S"), "Parsec stream started: polite", flush=True)
                elif was and not live_pol[0]:
                    print(time.strftime("%H:%M:%S"), "Parsec stream ended: full speed", flush=True)
        threading.Thread(target=_watch, daemon=True).start()
        polite = False
    if polite is None:
        polite = parsec_running()
    pol = lambda: live_pol[0] if live_pol is not None else polite
    if headroom is None:
        headroom = 6000 if polite else 4000
    rep = {"recordings": n_rec, "songs per moment": k_songs, "decision every s": every_s, "joins": list(JOINS)}
    D = torch.load(DATA, weights_only=False)
    y = D["y"].numpy()
    Fdim = D["x"].shape[-1]
    # 2026-12-11: the song event map as extra net inputs (conductor net only; the judge hears as before)
    from . import event_feats as EF
    NEV = EF.NEV if os.environ.get("CONDUCTOR_EV", "0") == "1" else 0
    FC = Fdim + NEV

    by = {}
    for i, mo in enumerate(D["moment"]):
        by.setdefault(mo, []).append(i)
    gate_all = sorted(mo for mo, ids in by.items() if len(ids) >= 2 and np.ptp(y[ids]) > 0.1)
    random.Random(17).shuffle(gate_all)
    gate = set(gate_all[fold::folds]) if fold is not None else set(gate_all[: int(len(gate_all) * gate_frac)])
    sfx = f"_fold{fold}" if fold is not None else ""
    try:                                                  # mid-run safety saves carry the last move threshold
        prev_theta = float(torch.load(MODEL, weights_only=False)["theta"])
    except Exception:
        prev_theta = 0.0
    rep["fold"] = fold
    train_idx = [i for i, mo in enumerate(D["moment"]) if mo not in gate]
    rep["gate moments (never trained on)"] = len(gate)

    dash = Dash("Conductor net self-training", ["teacher (judge)", "replay missions", "song intensity maps",
                                                "render candidates", "Conductor net", "gate"])
    npar = lambda mod: int(sum(p.numel() for p in mod.parameters()))
    dash.models([
        {"name": "Conductor net", "params": npar(conductor_net(Fdim)), "role": "ships",
         "note": "scores keep / remix / song change + join for every decision"},
        {"name": "Judge", "params": npar(judge_net(Fdim)) * judge_seeds, "role": "teacher", "note": "your ratings"},
        {"name": "SeamNet", "params": 4703417, "role": "teacher", "note": "crossfades only: does the blend sound natural"},
        {"name": "MERT-95M", "params": 94_400_000, "role": "teacher", "note": "intensity of every song vs the game"}])
    dash.kpi("gate moments held out", len(gate))

    # 1. judge
    t0 = time.time()
    dash.phase("teacher (judge)", total=judge_seeds * 600, unit="steps")
    yy = y[train_idx]
    dash.stage(sub=f"learning your taste from {len(train_idx):,} rated options in {len({D['moment'][i] for i in train_idx})} moments "
                   f"({len(gate)} moments held back for the gate); {judge_seeds} judges, averaged",
               bars_title="your ratings it learns from",
               bars=[(nm, float(k.mean()), int(k.sum())) for nm, k in (("good", yy > 0.6), ("unsure", (yy >= 0.4) & (yy <= 0.6)), ("bad", yy < 0.4))])
    # 2026-12-09 night: the judge as benched in R1/R3 - an ensemble, also learning the TRAINING half of your
    # transition ratings (w 0.5); the test half stays held out for gate 2.
    from . import transition_test as TT
    Qj = torch.load(TT.ITEMS, weights_only=False)
    Qjm = torch.zeros(len(Qj["x"]), TMAX, dtype=torch.bool)
    Qjm[:, :TT.T_LIVE] = True
    # 2026-12-10: the judge hears what the MERT student hears (bench R3: moments .623 vs .569 without). Its 48 dims
    # go after the usual inputs, for the rated clips (real audio) and, in self-play, for every rendered move.
    ears = os.environ.get("CONDUCTOR_JUDGE_EARS", "student") == "student"
    DJ, Qjx = D, Qj["x"]
    if ears:
        from .mert_student import FEATS as SFEATS
        SF = torch.load(SFEATS, weights_only=False)
        DJ = dict(D, x=torch.cat([D["x"], SF["moments"].float() * D["mask"][..., None]], -1))
        Qjx = torch.cat([Qj["x"], SF["transitions"].float()], -1)
        del SF
    jextra = (Qjx, Qjm, TT.set_pairs(Qj["sets"], "train"), 0.5)
    rep["judge"] = f"{judge_seeds} seeds + transition ratings (train half, w 0.5)" + (" + MERT student ears" if ears else "")
    # 2026-12-11 user "be efficient": the judges and every round's renders are cached on disk, keyed by exactly what
    # made them, so a pass that only changes rewards / the net skips the hour of rendering
    import hashlib, inspect
    from . import decisions as DM
    os.makedirs(RCACHE, exist_ok=True)
    jkey = hashlib.sha1(repr((RCACHE_V, inspect.getsource(DM._fit), inspect.getsource(DM.net), sorted(train_idx), judge_seeds,
                              ears, tuple(DJ["x"].shape), float(DJ["x"].double().sum()), tuple(Qjx.shape),
                              float(Qjx.double().sum()), jextra[2].tolist() if hasattr(jextra[2], "tolist") else jextra[2])
                             ).encode()).hexdigest()[:16]
    jpath = os.path.join(RCACHE, f"judges_{jkey}.pt")
    if os.path.exists(jpath):
        judges = []
        for st_, mu_, sd_ in torch.load(jpath, weights_only=False):
            jm = judge_net(DJ["x"].shape[-1]).cuda()
            jm.load_state_dict(st_)
            judges.append((jm.eval(), mu_.cuda(), sd_.cuda()))
        rep["judges"] = "from cache " + jkey
    else:
        judges = [_fit(DJ, train_idx, seed=s_, extra=jextra,
                       cb=lambda st, l, s_=s_: (dash.loss(f"judge {s_ + 1}", st, l), dash.spark(f"judge {s_ + 1} loss", l),
                                                dash.step(s_ * 600 + st)))
                  for s_ in range(judge_seeds)]
        torch.save([({k: v.cpu() for k, v in jm.state_dict().items()}, mu_.cpu(), sd_.cpu()) for jm, mu_, sd_ in judges], jpath)
        rep["judges"] = "trained, cached " + jkey
    del Qj, Qjm, Qjx, jextra
    wv = torch.tensor(ST._verdict_weights({D["moment"][i] for i in train_idx}), dtype=torch.float32).cuda()

    # 2026-12-10 (plan P1): reward = ensemble mean - w_spread x ensemble spread. Calls the 5 judges agree on are more
    # often right (R3: .80 vs split on transitions), so moves they argue about score lower.
    w_spread = float(os.environ.get("CONDUCTOR_W_SPREAD", "0.5"))
    rep["judge disagreement penalty (w_spread)"] = w_spread

    # 2026-12-11: agree-only. Judge calls the copies split on are ~coin flips (bench: 0.70 right when all agree, 0.52
    # when split), so on a moment where the mean's #1 pick is outside any copy's top AGREE_K, the judge abstains
    # (flat row -> zero after z), leaving the other teachers to decide.
    agree_k = int(os.environ.get("CONDUCTOR_AGREE_K", "0") or 0)
    rep["judge agree-only (top k, 0 = off)"] = agree_k
    agree_log = []
    judge_head = os.environ.get("CONDUCTOR_JUDGE_HEAD", "tags")          # tags (old: tags -> verdict weights) | verdict
    rep["judge reward from"] = judge_head

    def judge_raw(X, m):
        """Every judge copy's two readings: (verdict head, tags -> verdict weights), each (copies, N)."""
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16):       # 2026-12-10: ~2x faster, measured
                lg = [model((X - mu_) / sd_ * m[..., None], m) for model, mu_, sd_ in judges]
            return (torch.stack([torch.sigmoid(l[0].float()) for l in lg]),
                    torch.stack([torch.sigmoid(l[1].float()) @ wv.float() for l in lg]))   # fp32 out (numpy has no bf16)

    def judge(X, m, rows=False):
        return judge_mix(*judge_raw(X, m), rows=rows)

    def judge_mix(vv, vt, rows=False):
        # 2026-12-11: "verdict" = the Good/Bad head itself (pairs .564 vs tags route .532, OOF)
        v = vv.float() if judge_head == "verdict" else vt.float()
        out = v.mean(0) - w_spread * v.std(0) if len(judges) > 1 else v[0]
        if rows and agree_k and len(judges) > 1:
            vr, orow = v.view(len(judges), -1, A), out.view(-1, A)
            top = orow.argmax(1)                                              # (n,)
            rank = (vr > vr.gather(2, top[None, :, None].expand(len(judges), -1, 1))).sum(2)   # copies' rank of it
            ok = (rank < agree_k).all(0)
            agree_log.append(float(ok.float().mean()))
            orow = torch.where(ok[:, None], orow, orow.mean(1, keepdim=True))
            out = orow.reshape(-1)
        return out
    rep["judge s"] = round(time.time() - t0, 1)

    # 2. missions -> dense moments (fixed); candidates are drawn fresh every round
    t0 = time.time()
    dash.phase("replay missions", detail=f"a decision every {every_s:g} s, real timelines")
    miss = ST.missions(n_rec)
    real = dense_moments(miss, every_s)
    moms = ST.augment(real, copies, seed=1) if copies else real
    for m in real:
        m["aug"] = False
    rid = torch.tensor([m["rid"] for m in moms], device="cuda")
    by_rid = [[] for _ in real]
    for i_, m_ in enumerate(moms):
        by_rid[m_["rid"]].append(i_)
    A = 21 + N_DJ + N_JUMP + N_LEAD + len(IN_TAGS) * len(IN_JOINS) + k_songs * len(JOINS)
    rep["real moments"], rep["moments incl. made-up"], rep["candidates per moment"] = len(real), len(moms), A
    rep["rounds"] = rounds
    rep["moments with a song change or jump in the 10 s before"] = int(sum(m["changes"] > 0 for m in real))
    rep["moments s"] = round(time.time() - t0, 1)
    dash.kpi("real moments", len(real))
    dash.kpi("moments incl. made-up", len(moms))
    dash.kpi("candidates per moment", A)
    per = {}
    for m in real:
        per[m["src"].split("@")[0]] = per.get(m["src"].split("@")[0], 0) + 1
    mxp = max(per.values())
    dash.stage(sub=f"{len(per)} recorded missions -> {len(real):,} decisions (one every {every_s:g} s), {A} moves each: keep, "
                   f"20 stem remixes, {k_songs} library songs x {len(JOINS)} joins, new songs every round ({rounds} rounds); "
                   f"+{copies} made-up variants of each",
               bars_title="decisions per mission", bars=[(r, c / mxp, f"{c:,}") for r, c in sorted(per.items(), key=lambda kv: -kv[1])][:12])

    Gm = torch.tensor(np.stack([m["game"] for m in moms])).cuda()
    NG = Gm.shape[-1]
    NA = Fdim - NG - 6
    # 2026-12-11 user (24 GB card): the candidate store lives in system RAM; only each batch goes to the GPU (~15 MB,
    # ~1 ms over PCIe). Pass 9 filled VRAM to 24.1/24.5 GB and spilled into shared memory: 100% "busy" at 100 W.
    need = len(real) * A * TMAX * (NA + 12 + NEV) / 2 ** 20
    rep["candidate store MB (system RAM)"] = round(need)
    fm = free_mb()
    rep["free VRAM at start MB"], rep["polite (Parsec running)"] = fm, polite
    import psutil
    if need > psutil.virtual_memory().available / 2 ** 20 - 6000:
        raise RuntimeError(f"not enough free system RAM for the candidate store ({need:.0f} MB); lower songs per round")
    if True:                                                # hard cap, always: never spill into shared memory
        cap = (torch.cuda.memory_reserved() + (fm - headroom) * 2 ** 20) / torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(max(0.05, min(0.95, cap)))
        rep["polite memory cap MB"] = round(cap * torch.cuda.get_device_properties(0).total_memory / 2 ** 20)
    if polite:
        G.MAX_SONGS = 120                                   # song spectrogram cache ~0.6 GB instead of ~2 GB
    pace_t = [time.monotonic(), False]

    def pace():
        """Polite mode: after each burst of GPU work, idle for a share of it so other apps (Parsec) get the GPU."""
        if pol():
            if live_pol is not None and not pace_t[1]:
                torch.cuda.empty_cache()                          # stream just started: hand back cached VRAM
            pace_t[1] = True
            torch.cuda.synchronize()
            work = max(0.0, time.monotonic() - pace_t[0])          # monotonic: the wall clock can step backwards
            time.sleep(min(0.5, work * duty))
        pace_t[0] = time.monotonic()
        if not pol():
            pace_t[1] = False

    # song-match teacher, fitted on the training half of your quad/pair transition ratings (tempo, key, timbre)
    from . import transition_test as TT
    if not os.path.exists(TT.ITEMS):
        TT.build()
    Q = torch.load(TT.ITEMS, weights_only=False)
    q_tr = torch.tensor(TT.set_pairs(Q["sets"], "train"), device="cuda")
    q_te = torch.tensor(TT.set_pairs(Q["sets"], "test"), device="cuda")
    Qx, Qe = Q["x"].cuda(), Q["e"].cuda()
    if Qe.shape[-1] < NE:                                     # transition clips have no song history: not due
        Qe = torch.cat([Qe, torch.full((*Qe.shape[:-1], NE - Qe.shape[-1]), DUE_NONE, device="cuda")], -1)
    fe = lambda e: torch.stack([e[..., 1], e[..., 2], e[..., 3]], -1)            # tempo gap, key gap, timbre sim
    wm = torch.zeros(3, device="cuda", requires_grad=True)
    om = torch.optim.Adam([wm], lr=0.05)
    for _ in range(400):
        lm_ = torch.nn.functional.softplus(-(fe(Qe[q_tr[:, 0]]) - fe(Qe[q_tr[:, 1]])) @ wm).mean() + 1e-3 * (wm ** 2).sum()
        om.zero_grad()
        lm_.backward()
        om.step()
    wm = wm.detach()
    qd = lambda pr: (fe(Qe[pr[:, 0]]) - fe(Qe[pr[:, 1]])) @ wm
    qacc = lambda pr: round(float(((qd(pr) > 0).float() + 0.5 * (qd(pr) == 0).float()).mean()), 3)          # ties count half
    rep["song-match teacher (from your quad/pair ratings)"] = {"weights tempo/key/timbre": [round(float(v), 3) for v in wm],
                                                               "train half pairs": qacc(q_tr), "test half pairs": qacc(q_te)}
    rids = np.array([m["rid"] for m in moms])
    Lg = np.array([ST.game_level(m) for m in moms], np.float32)
    mv = np.array([move_belongs(m) for m in moms])
    may = np.array([may_change(m) for m in moms])
    rep["song change allowed (share of moments)"] = round(float(may.mean()), 3)
    rep["decisions where the game calls for a move"] = round(float(mv.mean()), 3)
    z = lambda a: (a - a.mean(1, keepdims=True)) / (a.std() + 1e-6)
    cal = torch.tensor(ST._calib()).cuda()
    meta_ = _meta()
    ttl = lambda k: (meta_.get(k) or {}).get("title", k)[:40] if k else "-"
    seen = set()
    R = {}

    def make_round(r):
        """Draw new library songs for every decision, render every move on the GPU, and let the teachers score them."""
        for k in ("Ac", "Hh", "E", "Ev"):
            R.pop(k, None)
        release()
        rng = random.Random(5 if r == 0 else 5 + 7919 * r)
        cands = [candidates(m, k_songs, rng) for m in real]
        joins = np.array([c[6] for c in cands[0]])
        tr0 = time.time()
        maps = level_maps(dash if r == 0 else None)
        flat = [c[1] for cs in cands for c in cs]
        Lm = cand_levels(flat, maps).reshape(len(real), A)
        del flat, maps
        release()
        rep.setdefault("level lookup s", []).append(round(time.time() - tr0, 1))

        tr0 = time.time()
        dash.phase("render candidates", total=len(real) * A, unit="candidates",
                   detail=f"round {r + 1}/{rounds}: {A} moves per moment" + (" (polite)" if polite else ""))
        dash.kpi("round", f"{r + 1}/{rounds}")
        seam, seam_src = _seam_net()
        import pickle as _pk
        h_ = hashlib.sha1(repr((RCACHE_V, jkey, seam_src, ears, NEV, TMAX, A, [m["T"] for m in real], float(cal.double().sum()),
                                [inspect.getsource(f_) for f_ in (candidates, dj_stems, seam_scores, _seam_net, _action,
                                                                  G.render_batch, G.features_batch, EF.ticks)],
                                [os.path.getmtime(f_) for f_ in sorted(glob.glob(os.path.join(HERE, "models", "*")) +
                                                                       glob.glob(os.path.join(HERE, "cache", "nn", "*student*")) +
                                                                       [EF.PKL]) if os.path.isfile(f_) and "conductor_net" not in f_])
                                ).encode())
        for cs in cands:
            h_.update(_pk.dumps([(c[1], c[2], c[3], c[5], c[6]) for c in cs], protocol=4))
        rkey = h_.hexdigest()[:16]
        rdir = os.path.join(RCACHE, f"round_{rkey}")
        hit = os.path.exists(os.path.join(rdir, "done"))
        adopt = os.environ.get("CONDUCTOR_RCACHE_ADOPT")         # a cache dir made by the same moves under an older key
        if not hit and adopt and r == 0 and os.path.exists(os.path.join(adopt, "done")):
            rdir, hit = adopt, True
            rep.setdefault("render cache", []).append("adopted " + os.path.basename(adopt))
        rep.setdefault("render cache", []).append(("hit " if hit else "miss ") + rkey)
        if ears:
            from .mert_student import load_student, SUB as S_SUB, TICK as S_TICK
            stu, s_mu, s_sd = load_student()
            from .teacher_check import EARS_CAL               # render -> real calibration (teacher_check ears)
            ecal = torch.load(EARS_CAL, weights_only=False) if os.path.exists(EARS_CAL) else {"w": torch.ones(48), "b": torch.zeros(48)}
            e_w, e_b = ecal["w"].cuda(), ecal["b"].cuda()
            SJ_ = np.zeros((len(moms), A), np.float32)
            VJ_ = torch.zeros(2, len(judges), len(moms), A, dtype=torch.float16)
        rep["seam teacher"] = seam_src + " (every change: song changes, jump points, own builds)"
        Ac = torch.zeros(len(real), A, TMAX, NA, dtype=torch.uint8)               # system RAM (see the store note)
        Hh = torch.zeros(len(real), A, TMAX, 6, dtype=torch.float16)
        Mk = torch.zeros(len(real), TMAX, dtype=torch.bool, device="cuda")
        Ev = torch.zeros(len(real), A, TMAX, NEV, dtype=torch.uint8)
        E = torch.tensor(np.array([[match(m["key"], c[5]) + [due_feat(m)] for c in cs] for m, cs in zip(real, cands)],
                                  np.float32)).cuda()
        # 2026-12-10 night: every change is scored for smoothness (the old "xfade" name match found none of the
        # live join labels, so the seam teacher scored nothing); keep / stem remixes have no seam
        xf = torch.tensor([j not in ("keep", "stem remix") for j in joins], device="cuda")
        xfn = xf.cpu().numpy()
        nxf = int(xfn.sum())
        SS_ = np.zeros((len(real), A), np.float32)
        ch = max(1, chunk * 51 // A // (2 if pol() else 1))         # 5-song-run batch size; half that when being polite
        dash.stage(sub=f"round {r + 1}/{rounds}: the GPU plays every move against the real mission audio and measures what you "
                       f"would hear; SeamNet listens to the {nxf} crossfades per decision", bars_title="coverage")
        t_feed = 0.0
        pace_t[0] = time.monotonic()
        for c0 in (range(0) if hit else range(0, len(real), ch)):
            part = list(range(c0, min(len(real), c0 + ch)))
            fl = [c for i in part for c in cands[i]]
            P = G.render_batch([c[1] for c in fl], 30.5, chunk=32 if pol() else 128)
            sel = xf.repeat(len(part))
            ss = torch.zeros(len(fl), device="cuda")
            if bool(sel.any()):
                ss[sel] = seam_scores(seam, P[sel], [c[4] for c, s in zip(fl, sel.tolist()) if s])
            H = G.features_batch(P, TMAX).view(len(part), A, TMAX, 6)
            if ears:                                  # MERT student on the rendered audio, aligned as _clip_mel does
                nT = max(1, int(P.shape[1] / G.FPS / S_TICK))
                SFc = torch.zeros(len(fl), TMAX, 48, device="cuda")
                with torch.no_grad():
                    for k0 in range(0, len(fl), 64):
                        lx = torch.log(P[k0:k0 + 64].float().clamp_min(0) + 1e-4).transpose(1, 2)        # (b, 80, F)
                        lx = torch.nn.functional.interpolate(lx, size=nT * S_SUB, mode="linear", align_corners=False)
                        xs_ = torch.full((len(lx), 80, TMAX * S_SUB), float(np.log(1e-4)), device="cuda")
                        w_ = min(nT, TMAX) * S_SUB
                        xs_[..., :w_] = lx[..., :w_]
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            SFc[k0:k0 + 64] = stu((xs_ - s_mu) / s_sd).float()
                        del lx, xs_
                SFc = (SFc * e_w + e_b).view(len(part), A, TMAX, 48)
            del P
            H[..., :5] = H[..., :5] * cal[:, 0] + cal[:, 1]
            T = torch.tensor([real[i]["T"] for i in part], device="cuda")
            live = torch.arange(TMAX, device="cuda")[None] < T[:, None]
            H[..., 5] = live[:, None].float()
            H[..., :5] *= live[:, None, :, None].float()
            Ac[c0:c0 + len(part)] = torch.tensor(np.stack([_action(c[2], c[3], "", TMAX) for c in fl])).view(len(part), A, TMAX, -1).to(torch.uint8)
            Hh[c0:c0 + len(part)] = H.half().cpu()
            Mk[c0:c0 + len(part)] = live
            if NEV:
                Ev[c0:c0 + len(part)] = EF.ticks([c[1] for c in fl], TMAX).view(len(part), A, TMAX, NEV).cpu()
            SS_[part] = ss.view(len(part), A).cpu().numpy()
            if ears:                                  # judge every moment (incl. made-up copies) of these renders now
                SFc = SFc * live[:, None, :, None].float()
                Ac_, Hh_ = Ac[c0:c0 + len(part)].cuda().float(), Hh[c0:c0 + len(part)].cuda().float()
                mis = [i_ for p_ in part for i_ in by_rid[p_]]
                loc = torch.tensor([j_ for j_, p_ in enumerate(part) for _ in by_rid[p_]], device="cuda")
                Xj = torch.cat([Gm[torch.tensor(mis, device="cuda")][:, None].expand(-1, A, -1, -1), Ac_[loc], Hh_[loc], SFc[loc]], -1)
                vv_, vt_ = judge_raw(Xj.reshape(len(mis) * A, TMAX, -1), live[loc].repeat_interleave(A, 0))
                VJ_[0][:, mis] = vv_.view(len(judges), len(mis), A).half().cpu()
                VJ_[1][:, mis] = vt_.view(len(judges), len(mis), A).half().cpu()
                del SFc, Ac_, Hh_, Xj
            pace()
            el = time.time() - tr0
            rate = round((c0 + len(part)) * A / max(el, 1e-6))
            dash.step((c0 + len(part)) * A, **{"candidates/s": rate})
            seen.update(c[5] for c in fl if c[5])
            if time.time() - t_feed > 2.5:
                t_feed = time.time()
                dash.spark("candidates/s", rate)
                dash.stage(bars=[("library songs auditioned (all rounds)", len(seen) / max(1, len(meta_)), f"{len(seen)}/{len(meta_)}"),
                                 ("decisions rendered this round", (c0 + len(part)) / len(real), f"{c0 + len(part):,}/{len(real):,}")])
                i0 = part[0]
                bx = int(np.argmax(np.where(xfn, SS_[i0], -1e9))) if nxf else None
                m0 = real[i0]
                dash.feed(f"{m0['src']} | playing {ttl(m0['key'])}"
                          + (f" | smoothest crossfade (SeamNet): {cands[i0][bx][0]}" if bx is not None else ""))
        del seam
        if ears:
            del stu
        G._gpu.release()
        if hit:
            ld = lambda n_: torch.load(os.path.join(rdir, n_ + ".pt"), weights_only=False)
            Ac, Hh, Ev = ld("Ac"), ld("Hh"), ld("Ev")
            assert Ac.shape == (len(real), A, TMAX, NA) and Ev.shape[-1] == NEV, f"render cache shape {tuple(Ac.shape)} does not fit"
            Mk.copy_(ld("Mk"))
            SS_[:] = ld("SS")
            if ears:
                VJ_ = ld("VJ")
        else:                                         # one file per tensor (bounded RAM); "done" marks it complete
            try:
                os.makedirs(rdir, exist_ok=True)
                for n_, v_ in (("Ac", Ac), ("Hh", Hh), ("Mk", Mk), ("Ev", Ev), ("SS", SS_)) + ((("VJ", VJ_),) if ears else ()):
                    torch.save(v_.cpu() if torch.is_tensor(v_) else v_, os.path.join(rdir, n_ + ".pt"))
                open(os.path.join(rdir, "done"), "w").close()
                old = sorted(glob.glob(os.path.join(RCACHE, "round_*")), key=os.path.getmtime)[:-RCACHE_KEEP]
                for d_ in old:                        # keep the newest few rounds (~10 GB each)
                    shutil.rmtree(d_, ignore_errors=True)
            except Exception as ex_:                  # a full disk must not cost the training
                rep.setdefault("render cache", []).append(f"save failed: {ex_!r}")
                shutil.rmtree(rdir, ignore_errors=True)
        if ears:                                      # the judge's call from the stored readings (head, spread, agree)
            for k0 in range(0, len(moms), 512):
                SJ_[k0:k0 + 512] = judge_mix(VJ_[0][:, k0:k0 + 512].cuda().reshape(len(judges), -1),
                                             VJ_[1][:, k0:k0 + 512].cuda().reshape(len(judges), -1),
                                             rows=True).view(-1, A).cpu().numpy()
        rep.setdefault("render s", []).append(round(time.time() - tr0, 1))
        R.update(Ac=Ac, Hh=Hh, Mk=Mk, E=E, Ev=Ev)

        # the teachers' verdict: judge + intensity fit everywhere; SeamNet only ranks crossfades; song match on song changes
        tr0 = time.time()
        if not ears:                                  # without ears the judge scores after the renders, as before
            SJ_ = np.zeros((len(moms), A), np.float32)
        for c0 in (range(0) if ears else range(0, len(moms), ch)):
            ix = torch.arange(c0, min(len(moms), c0 + ch), device="cuda")
            Xc, lv_, _ = build_j(ix)
            SJ_[c0:c0 + len(ix)] = judge(Xc.reshape(len(ix) * A, TMAX, -1), lv_.repeat_interleave(A, 0), rows=True).view(len(ix), A).cpu().numpy()
            pace()
        rep.setdefault("judge on all moments s", []).append(round(time.time() - tr0, 1))
        if agree_k:
            rep.setdefault("judge agrees (share of moments)", []).append(round(float(np.mean(agree_log)) if agree_log else 0.0, 3))
            agree_log.clear()
        mis = np.abs(Lm[rids] - Lg[:, None])
        ssz = np.zeros_like(SS_)
        if xfn.any():
            s_ = SS_[:, xfn]
            ssz[:, xfn] = (s_ - s_.mean(1, keepdims=True)) / (s_.std() + 1e-6)
        chg = (E[..., 0] > 0.5)
        msc = (fe(E) @ wm).masked_fill(~chg, 0.0).cpu().numpy()
        chn = chg.cpu().numpy()
        mz = np.zeros_like(msc)
        if chn.any():
            mz[chn] = (msc[chn] - msc[chn].mean()) / (msc[chn].std() + 1e-6)
        S = z(SJ_) + w_seam * ssz[rids] - w_level * z(mis) + w_match * mz[rids]
        S[:, 0] += w_stay * (~mv)                                 # no call for a move: leaving the music alone wins
        from . import gpu_routes as GR
        if w_run:                                                 # 2026-12-10 night: the shadow ran songs out after
            RB = np.zeros((len(real), A), np.float32)             # 30-180 s (28/46 changes forced) - near the end, with
            for i, (m, cs) in enumerate(zip(real, cands)):        # no song change allowed, looping back is the move
                ma = meta_.get(m["key"])
                if ma is None or ma["len"] - m["pdec"] >= GR.RUNWAY_S or may_change(m) or song_due(m) >= -SONG_LEEWAY:
                    continue
                for a_, c in enumerate(cs):
                    if c[6] == "jump point" and " -> " in c[0]:
                        frm, to = (float(v.strip().rstrip("s").split()[-1]) for v in c[0].split("(~")[0].split("->"))
                        if to < frm - GR.RUNWAY_GAIN:
                            RB[i, a_] = 1.0
                    elif GR.SEAMLESS and c[6] in IN_LABELS and " -> @" in c[0]:   # or an AI blend back
                        if float(c[0].split(" -> @")[1].split("s")[0]) < m["pdec"] - GR.RUNWAY_GAIN:
                            RB[i, a_] = 1.0
            S += w_run * RB[rids]
            rep.setdefault("loop-back targets (share of moments)", []).append(round(float((RB[rids].max(1) > 0).mean()), 3))
        if w_loop:                                                # 2026-12-10 user: loop within the same part for as
            LB = np.zeros((len(real), A), np.float32)             # long as the game holds its band; move to other parts
            struct_ = GR.struct()                                 # through the song's own build/bridge when the band
            for i, (m, cs) in enumerate(zip(real, cands)):        # shifts; change songs by crossfade when it dips
                st_ = struct_.get(m["key"])
                cur_ = GR.part_at(st_, m["pdec"]) if st_ else None
                if cur_ is None:
                    continue
                shift = level_shift(m)
                pend = cur_[1] - m["pdec"] <= 8.0 and not GR.same_part(cur_, GR.part_at(st_, cur_[1] + 0.05))
                pend = pend and song_due(m) < -SONG_LEEWAY             # a due song shouldn't loop - it should leave
                dip = may_change(m) and past_level(m) <= LULL
                for a_, c in enumerate(cs):
                    if c[6] == "jump point" and " -> " in c[0]:          # a loop = lands in the same part
                        to_ = float(c[0].split("(~")[0].split("->")[1].strip().rstrip("s"))
                        LB[i, a_] = float(pend and abs(shift) < SURGE and GR.same_part(cur_, GR.part_at(st_, to_)))
                    elif c[6] == "own build/bridge" and " -> " in c[0]:   # up: build-up into a hotter part;
                        hot = c[0].rsplit("-> ", 1)[1].strip() in ("peak", "horde", "skirmish")   # down: a calmer one
                        LB[i, a_] = float(shift >= SURGE and hot or shift <= -SURGE and not hot)
                    elif c[6] in IN_LABELS and " loop -> " in c[0]:    # 2026-12-10: a loop can be a DJ/AI blend too
                        LB[i, a_] = float(pend and abs(shift) < SURGE)
                    elif c[6] in SONG_CHANGE and c[6] not in XFADES:   # at a dip, leave by crossfade: other
                        LB[i, a_] = -float(dip)                    # joins lose (crossfades get no bonus, so dips
                                                                   # don't become a reason to change songs)
            S += w_loop * LB[rids]
            rep.setdefault("loop/bridge/crossfade targets (share of moments)", []).append(
                round(float((LB[rids].max(1) > 0).mean()), 3))
        if w_due:                                                 # 2026-12-10 user: "we're expecting you to change here"
            DB = np.zeros((len(real), A), np.float32)             # / "you're coming up to a change and you did, well
            chg_ = np.isin(joins, list(SONG_CHANGE))              # done": once the song has played its own length
            xf_ = np.isin(joins, list(XFADES))                    # (-15 s), blending out at an opportunity wins; 15 s
            for i, m in enumerate(real):                          # past it, staying loses
                due = song_due(m)
                if due < -SONG_LEEWAY or not may_change(m):
                    continue
                DB[i, xf_] = 1.0
                if due >= SONG_LEEWAY:
                    DB[i, ~chg_] = -min(1.0, (due - SONG_LEEWAY) / 30.0 + 0.5)
            S += w_due * DB[rids]
            rep.setdefault("song-length targets (share of moments due a change)", []).append(
                round(float((DB[rids].max(1) > 0).mean()), 3))
        w_react = float(os.environ.get("CONDUCTOR_W_REACT", "0") or 0)
        JUMP_PEN = float(os.environ.get("CONDUCTOR_JUMP_PEN", "0.3") or 0.3)   # 2026-12-11 (G4): pass 6 raises it
        if w_react:                                               # 2026-12-10 user (goals G2/G4): react to every change,
            from .decisions import TICK as D_TICK                 # (run() imports TICK locally later)
            k_dec = int(DEC / D_TICK)

            def _event(m):                                        # through blends - a burster goes off: the song's big
                """(something kicked off, it cleared, which way the crowd level jumped)"""
                sh = level_shift(m)
                kb = float(np.max(m["game"][max(0, k_dec - 5):k_dec + 1, 12])) * 10.0 if len(m["game"]) > k_dec else 0.0
                return bool(sh >= SURGE or kb >= 8.0), bool(sh <= -SURGE), int(sh >= SURGE) - int(sh <= -SURGE)
            # 2026-12-12 review: a made-up variant (crowd scaled, time warped) often no longer HAS its real moment's surge;
            # 35 % were still told to react. One credit row per (real moment, event) pair that really occurs.
            ent: dict = {}
            er = np.array([ent.setdefault((int(r_), _event(m)), len(ent)) for r_, m in zip(rids, moms)])
            ent_l = list(ent)
            real_e, cands_e = [real[r_] for r_, _ in ent_l], [cands[r_] for r_, _ in ent_l]
            ent_r = np.array([r_ for r_, _ in ent_l])
            RX = np.zeros((len(ent_l), A), np.float32)
            dj_ban = np.zeros((len(ent_l), A), bool)
            tag_of = lambda nm: next((t for t in IN_TAGS if f" {t} -> " in nm), None)   # moment blends in
            ins = np.isin(joins, list(IN_LABELS))
            jp = joins == "jump point"
            for i, (m, cs) in enumerate(zip(real_e, cands_e)):
                up_ev, down_ev, shs = ent_l[i][1]
                RX[i, jp] = -JUMP_PEN                             # a plain quick-fade jump only when nothing blends better
                # 2026-12-11 pass 10 (G7/G8): pass 9 stripped the melody mid-horde and mid-boss with "drums build 4 bars"
                # (132/188 low-melody crowd ticks, 49/62 not-full boss ticks). In the 8 s the move plays: 15+ near ->
                # no DJ move that pulls the melody; boss -> no DJ move at all. Overrides any reaction credit below.
                gw = m["game"][k_dec:k_dec + int(8.0 / D_TICK) + 1]
                crowd_up = len(gw) and float(gw[:, 10].max()) * 30.0 >= 15.0
                boss_on = len(gw) and bool(((gw[:, 3] > 0.5) | (gw[:, 8] > 0.5)).any())
                if crowd_up or boss_on:
                    for a_, c in enumerate(cs):
                        if c[0].startswith("dj: ") and (boss_on or c[0][4:].startswith(("drums build", "beat only"))):
                            dj_ban[i, a_] = True
                if not (up_ev or down_ev):
                    continue
                RX[i, 0] = -1.0                                   # something happened: doing nothing loses
                for a_, c in enumerate(cs):
                    if c[0].endswith("stays)"):                   # nothing happens in this slot: no credit
                        continue
                    t_ = tag_of(c[0]) if ins[a_] else None
                    if t_ == "hot":
                        RX[i, a_] = 1.0 if up_ev else -0.5
                    elif t_ == "calm":
                        RX[i, a_] = 1.0 if down_ev else -0.5
                    elif c[0].startswith("dj: "):                 # 2026-12-11 user: DJ moves are THE reaction
                        kind, L = c[0][4:].rsplit(" ", 2)[0], int(c[0].rsplit(" ", 2)[1])
                        if up_ev:                                 # drop out for a bar or two, slam back on the hit
                            RX[i, a_] = {"drums out": 1.0, "melody only": 1.0, "drums build": 0.7}.get(kind, 0.0) if L <= 2 \
                                else 0.0                          # 2026-12-11 pass 10: no 4-bar builds (pass 9 spammed them)
                        else:                                     # cleared: strip it back and let it breathe
                            RX[i, a_] = {"melody only": 1.0, "drums out": 1.0, "beat only": 0.7}.get(kind, 0.0) if L >= 4 else 0.3
                    elif c[6] == "own build/bridge" and DJ_STEMS:
                        RX[i, a_] = 1.0 if up_ev else 0.0         # the song's own build-up into a hotter part
                    elif c[6] == "stem remix" and down_ev:
                        RX[i, a_] = 0.5                           # cleared: dropping to drums + bass also answers
            # 2026-12-11 user: "find a way to remix the song, layer in parts of it, or change to a different part in
            # reaction rather than ducking - reward it a point for that". On a game event: an in-song jump to a part of
            # the right heat, an in-song blend (hot/calm), its own build/bridge on a surge: +W_REMIX on top.
            W_REMIX = float(os.environ.get("CONDUCTOR_W_REMIX", "1.0") or 0)
            # ... "and only on the bar: a transition or remix in the middle of a bar earns nothing". Every reaction
            # credit needs the switch on a downbeat of the playing song AND (in-song) the landing on one of the target.
            W_HOOK = float(os.environ.get("CONDUCTOR_W_HOOK", "0") or 0)
            W_EARLY = float(os.environ.get("CONDUCTOR_W_EARLY", "1.5") or 0)
            BAR_TOL = float(os.environ.get("CONDUCTOR_BAR_TOL", "0.08"))
            from . import gpu_routes as GR_
            st_all = GR_.struct()
            TIER_UP = {"explore": 0, "bridge": 0, "build": 1, "skirmish": 2, "horde": 3, "peak": 4}
            def _on_db(key, t):
                st_ = st_all.get(key)
                if not st_ or t is None or not len(st_["db"]):
                    return False
                return float(np.min(np.abs(np.asarray(st_["db"], np.float64) - t))) <= BAR_TOL
            W_BOSS = float(os.environ.get("CONDUCTOR_W_BOSS", "2") or 0)
            needs_ = [needs_peak(m) for m in real_e]
            for i in np.flatnonzero(needs_) if GR_.BOSS else ():
                RX[i, 0] = -W_BOSS                                # staying off the peak with a boss up loses
            rep.setdefault("boss up, no peak playing (share of moments)", []).append(round(float(np.mean(needs_)), 4))
            n_cred, n_off = 0, 0
            for i, (m, cs) in enumerate(zip(real_e, cands_e)):
                up_ev, down_ev, shs = ent_l[i][1]
                st_cur = st_all.get(m["key"])
                npre = len(m["pre"])
                may_i = may_change(m)
                tier_now = TIER_UP.get(GR_.role_at(st_cur, m["pdec"]), 0) if st_cur else 0
                for a_, c in enumerate(cs):
                    if a_ == 0 or c[0].endswith("stays)"):
                        continue
                    ct, segs = float(c[4]), c[1]
                    # where it lands: the target song's open-ended part (the old lookup missed every crossfade, whose new
                    # song fades in after the switch, and took an echo's tail of the OLD song for the landing)
                    land = next((s_ for s_ in reversed(segs[npre:]) if s_.get("t1", 1e9) >= 1e3 and s_["key"] == c[5]), None) if c[5] else \
                        next((sg_ for sg_ in segs[npre:] if sg_.get("t0", 0) <= ct + 1e-3 < sg_.get("t1", 1e9)), None)
                    same = land is not None and land.get("key") == m["key"]
                    # the bonus: reacting by remixing / moving inside the song
                    if W_REMIX and (up_ev or down_ev) and same and not c[0].startswith("dj: "):
                        t_land = land["at"] + (ct - land["t0"]) * land.get("rate", 1.0)
                        tier_to = TIER_UP.get(GR_.role_at(st_cur, t_land), 0) if st_cur else 0
                        tag_ = tag_of(c[0]) if ins[a_] else None
                        right = (tag_ == "hot" and up_ev) or (tag_ == "calm" and down_ev) or                                 (c[6] == "own build/bridge" and up_ev) or                                 (jp[a_] and ((up_ev and tier_to > tier_now) or (down_ev and tier_to < tier_now)))
                        if right:
                            RX[i, a_] = max(RX[i, a_], 0.0) + W_REMIX
                    # 2026-12-12: hooks, risers and drum fills when it kicks off - the trainer's way of building a moment
                    if W_HOOK and up_ev and not c[0].startswith("dj: "):
                        st_b = st_all.get(c[5]) if c[5] else None
                        used_ = c[0].split("[", 1)[1].split("]", 1)[0] if "[" in c[0] else ""
                        hooky = used_ in ("strip2", "strip4", "fill1") or (used_.startswith("gen") and "h0" not in used_
                                                                            and st_b is not None and len(st_b["hooks"]) > 0)
                        if hooky and (tag_of(c[0]) if ins[a_] else "hot") == "hot":
                            RX[i, a_] = max(RX[i, a_], 0.0) + W_HOOK
                    # 2026-12-12: a big moment may bring a new song in early; worth more the longer this one has played
                    if EARLY_S and shs and may_i and c[6] in SONG_CHANGE and c[5] in st_all:
                        heat = TIER_UP.get(GR_.role_at(st_all[c[5]], land["at"] + (ct - land["t0"]) * land.get("rate", 1.0))
                                           if land is not None and land.get("key") == c[5] else "build", 1)
                        if (shs > 0 and heat >= 2) or (shs < 0 and heat <= 1):
                            ln_ = max(60.0, float(meta_[m["key"]]["len"]) if m["key"] in meta_ else 180.0)
                            RX[i, a_] = max(RX[i, a_], 0.0) + W_EARLY * float(np.clip((m.get("song_s", 0.0) - EARLY_S)
                                                                                     / max(20.0, 0.5 * ln_), 0.25, 1.0))
                    # 2026-12-12: a boss is up and no peak is playing: getting to one (this song's or a boss song's) wins
                    if GR_.BOSS and needs_[i]:
                        to_peak = land is not None and land.get("key") in st_all and c[6] not in ("keep", "stem remix") and \
                            GR_.at_peak(land["key"], land["at"] + (ct - land["t0"]) * land.get("rate", 1.0) + 0.05)
                        RX[i, a_] = max(RX[i, a_], 0.0) + W_BOSS if to_peak else -W_BOSS
                    # the bar rule: credit only on the bar
                    if RX[i, a_] > 0:
                        n_cred += 1
                        # the bar of the playing song is checked where the blend STARTS (it was checked at the landing,
                        # which threw away ~90 % of the credit of blends into another song and kept the hard cuts')
                        t_sw = segs[npre]["t1"] if segs[npre].get("t1", 1e4) < 1e3 else ct
                        a_t = m["pdec"] + (t_sw - DEC)
                        ok = _on_db(m["key"], a_t)
                        if ok and same:
                            ok = _on_db(m["key"], land["at"] + (ct - land["t0"]) * land.get("rate", 1.0))
                        if not ok:
                            RX[i, a_] = 0.0
                            n_off += 1
            rep.setdefault("reaction credits dropped for landing mid-bar (share)", []).append(round(n_off / max(1, n_cred), 3))
            if DJ_STEMS:
                # 2026-12-11 user: reacting never earns more than sounding seamless; seamless AND reacting = double.
                # The reaction credit is scaled by how seamless the move is (SeamNet, 0..1; beat-grid stem moves = 1),
                # so a clunky reaction earns ~nothing on top, a seamless one earns as much again as its seam credit.
                q = np.where(xfn[None, :], 1.0 / (1.0 + np.exp(-2.0 * ssz)), 1.0) * np.ones_like(ssz)
                RX = np.where(RX > 0, RX * q[ent_r], RX)
            RX[dj_ban] = -1.5
            rep.setdefault("DJ moves banned (melody out in a crowd / any in a boss), share of DJ options", []).append(
                round(float(dj_ban.sum() / max(1, sum(c[0].startswith("dj: ") for c in cands[0]) * len(ent_l))), 3))
            S += w_react * RX[er]
            rep.setdefault("react targets (share of moments with a game event)", []).append(
                round(float((RX[er].max(1) > 0).mean()), 3))
        # an empty slot ("none here: stays") is the same audio as keep: keep is the only way to do nothing
        S[np.array([[c[0].endswith("stays)") for c in cs] for cs in cands])[rids]] = -1e4
        S[np.ix_(~may, np.isin(joins, list(SONG_CHANGE)))] = -1e4  # song changes only when allowed (may_change)
        R.update(cands=cands, joins=joins, S=S, best=S.argmax(1), tgt=torch.softmax(torch.tensor(S, device="cuda") * 3.0, 1),
                 Lm=Lm)
        if DJ_STEMS:                                              # how often the teachers' pick is a DJ stem move
            isdj = np.array([[c[0].startswith("dj: ") for c in cs] for cs in cands])
            rep.setdefault("teachers' favourite: DJ stem moves (share)", []).append(
                round(float(isdj[rids, R["best"]].mean()), 3))

    def build_j(ix):                                          # the judge's inputs (no event map)
        r_ = rid[ix]
        rc = r_.cpu()
        return torch.cat([Gm[ix][:, None].expand(-1, A, -1, -1), R["Ac"][rc].cuda(non_blocking=True).float(),
                          R["Hh"][rc].cuda(non_blocking=True).float()], -1), R["Mk"][r_], R["E"][r_]

    def build(ix):                                            # the conductor net's inputs (+ the song event map)
        X, m, e = build_j(ix)
        if NEV:
            X = torch.cat([X, R["Ev"][rid[ix].cpu()].cuda(non_blocking=True).float() / 255.0], -1)
        return X, m, e

    make_round(0)
    joins = R["joins"]
    share = lambda picks: {j: round(float((joins[picks] == j).mean()), 3) for j in ("keep", "stem remix") + tuple(n for n, _ in JUMPS) + IN_LABELS + JOINS}
    rep["teachers' favourite move (share)"] = share(R["best"])
    rep["music level vs game level, keep (corr)"] = round(float(np.corrcoef(R["Lm"][rids, 0], Lg)[0, 1]), 3)

    # 5. Conductor net (normalisation fixed from round 0)
    t0 = time.time()
    torch.manual_seed(0)
    Ac, Hh, Mk = R["Ac"], R["Hh"], R["Mk"]
    sm = Mk[rid]
    gmu, gsd = Gm[sm].mean(0), Gm[sm].std(0) + 1e-3
    sub = torch.randperm(len(real), device="cuda")[:300]
    xr_ = torch.cat([Ac[sub.cpu()].cuda().float(), Hh[sub.cpu()].cuda().float()], -1).permute(0, 2, 1, 3)[Mk[sub]].reshape(-1, NA + 6)
    rmu, rsd = xr_.mean(0), xr_.std(0) + 1e-3
    del xr_, Ac, Hh, Mk, sm
    # event map inputs are 0..1 already: left raw, so rated clips (no map: zeros, has_ev 0) stay exactly zero
    mu = torch.cat([gmu, rmu, torch.zeros(NEV, device="cuda")])
    sd = torch.cat([gsd, rsd, torch.ones(NEV, device="cuda")])
    srcs = sorted({m["src"].split("@")[0] for m in real})
    random.Random(3).shuffle(srcs)
    cnt = {r: sum(m["src"].split("@")[0] == r for m in real) for r in srcs}
    hold, acc = set(), 0
    for r in srcs:
        if len(srcs) > 1 and acc < 0.2 * len(real) and acc + cnt[r] < 0.4 * len(real):
            hold.add(r)
            acc += cnt[r]
    va = [i for i, m in enumerate(moms) if m["src"].split("@")[0] in hold and not m.get("aug")]
    tr = [i for i, m in enumerate(moms) if m["src"].split("@")[0] not in hold]
    if not va:
        ids = [i for i, m in enumerate(moms) if not m.get("aug")]
        random.Random(3).shuffle(ids)
        vr = {moms[i]["rid"] for i in ids[: len(ids) // 10]}
        va = [i for i in ids if moms[i]["rid"] in vr]
        tr = [i for i, m in enumerate(moms) if m["rid"] not in vr]
    rep["training moments"], rep["unseen-mission moments"] = len(tr), len(va)
    tr_t, va_t = torch.tensor(tr, device="cuda"), torch.tensor(va, device="cuda")
    Dx, Dm = D["x"].cuda(), D["mask"].cuda()
    De = torch.tensor(_rated_match(D)).cuda()
    rep["rated options with known song match"] = int((De[:, 4] > 0).sum())
    pairs = torch.tensor([(a, b) for mo, ids in by.items() if mo not in gate for a in ids for b in ids if y[a] > y[b] + 0.3],
                         device="cuda")
    rep["rated anchor pairs"] = int(len(pairs))
    rep["transition anchor pairs (quad/pair training half)"] = int(len(q_tr))
    Qm = torch.zeros(len(Qx), TMAX, dtype=torch.bool, device="cuda")
    Qm[:, :TT.T_LIVE] = True
    cnet = conductor_net(FC, drop=drop).cuda()
    opt = torch.optim.AdamW(cnet.parameters(), lr=6e-4, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-4, total_steps=steps, pct_start=0.1)
    nb = max(1, min(32 * 69 // A * int(os.environ.get("CONDUCTOR_NB_MULT", "4")), len(tr)))   # 2026-12-11: x4, the store is off the card
    # live, the app only knows the game up to the decision: the net never sees the game after it (the teachers do)
    from .decisions import TICK
    past = torch.ones(TMAX, FC, device="cuda")
    past[int(DEC / TICK) + 1:, :NG] = 0.0
    padx = lambda x: torch.nn.functional.pad(x.float(), (0, FC - x.shape[-1])) if x.shape[-1] < FC else x.float()
    norm = lambda x, m: ((padx(x) - mu) / sd) * m[..., None] * past
    mvt = torch.tensor(mv, dtype=torch.float32, device="cuda")
    # 2026-12-10 user: the net rides the 3 stems with the game. Starting teacher (training-only) = set 5A as the clip
    # reviews found it: the crowd level at the decision (boss = full) against how hot the playing music already is -
    # a cleared crowd under a hot part pulls the melody right down, drums partly, bass a little; a calm part isn't
    # ducked further. Self-training (judge on rendered gains) refines it later.
    if w_stems:
        cr = np.array([min(1.0, float(ST.crowd_curve(m)[int(DEC / TICK)]) / 3.0) for m in moms], np.float32)
        # 2026-12-10 goals G1: the ride follows the crowd itself (it barely moved when calm parts were exempt)
        tt = cr if os.environ.get("CONDUCTOR_STEMS_CROWD", "1") == "1" else np.maximum(cr, 1.0 - np.clip(R["Lm"][rids, 0], 0, 3) / 3.0)
        # 2026-12-11 user: "it ducks the melody far too aggressively - full with enemies near, off without; sounds like
        # someone turning the volume up and down". The teacher had top = 0.15 + 0.85 x crowd. Now a gentle ride above a
        # floor (default 0.6): big drops are left to bar-locked DJ moves and in-song jumps, which earn the reaction credit.
        TOPF = float(os.environ.get("CONDUCTOR_TOP_FLOOR", "0.6"))
        STG = torch.tensor(np.stack([0.75 + 0.25 * tt, 0.85 + 0.15 * tt, TOPF + (1.0 - TOPF) * tt], 1), device="cuda")
        rep["stem teacher (drums, bass, top) mean"] = [round(float(v), 3) for v in STG.mean(0)]

    def scores(ix):
        out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for k in range(0, len(ix), 48):
                vb = ix[k:k + 48]
                Xv, mv_, ev = build(vb)
                mv_ = mv_.repeat_interleave(A, 0)
                sc, ml = cnet(norm(Xv.reshape(len(vb) * A, TMAX, -1), mv_), mv_, ev.reshape(len(vb) * A, -1), both=True)
                out.append((sc.float().view(len(vb), A), ml.float().view(len(vb), A)[:, 0]))
        return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])

    best_vl, best_state, best_step = 1e9, None, 0
    per_round = -(-steps // rounds)
    step = 0
    deadline = float(os.environ.get("CONDUCTOR_DEADLINE", "0") or 0)    # unix time: no new round after this
    best_gate, gate_state, gate_round = -1.0, None, -1
    PATIENCE = int(os.environ.get("CONDUCTOR_PATIENCE", "4") or 0)          # rounds without a better gate before stopping (0 = off)
    t_round = time.time()

    def gate_now():
        """Held-out gate after a round: moments you rated (pairs ordered like you) + transitions test half."""
        cnet.eval()
        with torch.no_grad():
            sn = np.concatenate([cnet(norm(Dx[k:k + 128], Dm[k:k + 128]), Dm[k:k + 128], De[k:k + 128]).float().cpu().numpy()
                                 for k in range(0, len(Dx), 128)])
            qs_ = torch.cat([cnet(norm(Qx[k:k + 256], Qm[k:k + 256]), Qm[k:k + 256], Qe[k:k + 256]).float()
                             for k in range(0, len(Qx), 256)])
        cnet.train()
        ok = n = 0
        for mo in gate:
            ids = by[mo]
            for a_ in ids:
                for b_ in ids:
                    if y[a_] > y[b_] + 0.3:
                        n += 1
                        ok += sn[a_] > sn[b_]
        g1 = ok / max(1, n)
        g2 = float((qs_[q_te[:, 0]] > qs_[q_te[:, 1]]).float().mean()) if len(q_te) else 0.5
        return round(g1, 3), round(g2, 3)
    stop_now = False
    plat = {"ref": float("inf"), "n": 0, "hit": False}
    for r in range(rounds):
        if stop_now:
            break
        if r and deadline and time.time() + 1.1 * (time.time() - t_round) / r > deadline:
            rep["stopped at the deadline after rounds"] = r
            break
        if r:
            cnet_state = {k: v.detach().clone() for k, v in cnet.state_dict().items()}
            # 2026-12-10 night: drop last round's candidate store BEFORE building the next one; holding both
            # overflowed 24 GB into shared memory and stalled round 2 for 30+ min
            for k_ in ("Ac", "Hh", "Mk", "E", "tgt"):
                R.pop(k_, None)
            release()
            make_round(r)
            cnet.load_state_dict(cnet_state)
        cands, S, best, tgt = R["cands"], R["S"], R["best"], R["tgt"]
        fav = share(best)
        mxf = max(fav.values()) or 1
        dash.phase("Conductor net", total=steps, unit="steps",
                   detail=f"round {r + 1}/{rounds}: learns the teachers' verdict over every candidate move")
        dash.step(step)
        dash.stage(sub=f"round {r + 1}/{rounds}: {len(tr):,} training moments, {len(va):,} from missions it never sees; plus "
                       f"{len(pairs):,} rated pairs and {len(q_tr):,} transition pairs from you as anchors",
                   bars_title="what the teachers want this round (target)",
                   bars=[(j, v / mxf, f"{100 * v:.0f}%") for j, v in sorted(fav.items(), key=lambda kv: -kv[1])])
        pace_t[0] = time.monotonic()
        for _ in range(min(per_round, steps - step)):
            if plat["hit"]:                                  # 2026-12-11 user: levelled off -> stop, evaluate the best
                stop_now = True
                break
            if step % 50 == 0 and os.path.exists(STOP_FILE):   # 2026-12-11 user: "call it" -> keep the best, evaluate
                os.remove(STOP_FILE)
                rep["stopped by hand at step"] = step
                dash.log(f"stopped by hand at step {step}: evaluating the best checkpoint")
                stop_now = True
                break
            b = tr_t[torch.randint(len(tr_t), (nb,), device="cuda")]
            Xb, mb, eb = build(b)
            m_ = mb.repeat_interleave(A, 0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if w_stems:
                    lo, ml, sg = cnet(norm(Xb.reshape(nb * A, TMAX, -1), m_), m_, eb.reshape(nb * A, -1), stems=True)
                else:
                    lo, ml = cnet(norm(Xb.reshape(nb * A, TMAX, -1), m_), m_, eb.reshape(nb * A, -1), both=True)
                lo = lo.float().view(nb, A)
                loss = -(tgt[b] * torch.log_softmax(lo, 1)).sum(1).mean()
                loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(ml.float().view(nb, A)[:, 0], mvt[b])
                if w_stems:                                       # gains for the music as it plays (the keep candidate)
                    loss = loss + w_stems * torch.nn.functional.mse_loss(sg.float().view(nb, A, 3)[:, 0], STG[b])
                if len(pairs):
                    pb = pairs[torch.randint(len(pairs), (128,), device="cuda")]
                    ia, ib = pb[:, 0], pb[:, 1]
                    sa = cnet(norm(Dx[ia], Dm[ia]), Dm[ia], De[ia]).float()
                    sb = cnet(norm(Dx[ib], Dm[ib]), Dm[ib], De[ib]).float()
                    loss = loss + 0.5 * torch.nn.functional.softplus(sb - sa).mean()
                if len(q_tr):                                                     # your transition ratings (training half)
                    qb = q_tr[torch.randint(len(q_tr), (128,), device="cuda")]
                    qa_, qb_ = qb[:, 0], qb[:, 1]
                    sa = cnet(norm(Qx[qa_], Qm[qa_]), Qm[qa_], Qe[qa_]).float()
                    sb = cnet(norm(Qx[qb_], Qm[qb_]), Qm[qb_], Qe[qb_]).float()
                    loss = loss + 0.5 * torch.nn.functional.softplus(sb - sa).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cnet.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 10 == 0:
                pace()
            if step % 200 == 0 or step == steps - 1:
                cnet.eval()
                lv, _ = scores(va_t)
                vl = float(-(tgt[va_t] * torch.log_softmax(lv, 1)).sum(1).mean())
                agree = float((lv.argmax(1).cpu().numpy() == best[va]).mean())
                if vl < best_vl:
                    best_vl, best_step = vl, step
                    best_state = {k: v.detach().clone() for k, v in cnet.state_dict().items()}
                # level-off cut: no >= MIN_GAIN relative improvement of the unseen loss in STEP_PATIENCE checks
                if vl < plat["ref"] * (1 - MIN_GAIN):
                    plat["ref"], plat["n"] = vl, 0
                else:
                    plat["n"] += 1
                    if STEP_PATIENCE and plat["n"] >= STEP_PATIENCE and step >= MIN_STEPS:
                        plat["hit"] = True
                        rep["levelled off at step"] = step
                        dash.log(f"levelled off at step {step} (unseen loss {vl:.3f}, under {100 * MIN_GAIN:g}% better in "
                                 f"{STEP_PATIENCE * 200} steps): evaluating the best checkpoint")
                cnet.train()
                k = va[(step // 200) % len(va)]                            # one unseen moment, live on the dashboard
                with torch.no_grad():
                    Xk, mk, ek = build(torch.tensor([k], device="cuda"))
                    mk = mk.repeat_interleave(A, 0)
                    xk = norm(Xk.reshape(A, TMAX, -1), mk)
                    dash.net(cnet, xk, mk, ek.reshape(A, -1))
                dash.sample(_sample(moms[k], [c[0] for c in cands[moms[k]["rid"]]], S[k], torch.softmax(lv[va.index(k)], 0).cpu().numpy()))
                dash.loss("train", step, float(loss.detach()))
                dash.loss("unseen missions", step, vl)
                dash.step(step, **{"agrees with teachers (unseen)": round(agree, 3)})
                dash.spark("agrees with teachers, unseen", round(agree, 3), x=step)
                dash.spark("unseen loss", round(vl, 3), x=step)
                pk = int(lv[va.index(k)].argmax())
                names_k = cands[moms[k]["rid"]]
                dash.feed(f"step {step}: {moms[k]['src']} | net: {names_k[pk][0]} | teachers: {names_k[int(best[k])][0]}"
                          + ("  (match)" if pk == int(best[k]) else ""))
            step += 1
        rep.setdefault("unseen loss after each round", []).append(round(vl, 3))
        rep.setdefault("agrees with teachers after each round", []).append(round(agree, 3))
        if best_state is not None and rounds == 1:               # the best weights, not the last ones
            cnet.load_state_dict(best_state)
        g1, g2 = gate_now()
        if w_stems:                                           # stem gains on missions it never trained on
            cnet.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                vb = va_t[:256]
                Xv, mv_, ev = build(vb)
                m2 = mv_.repeat_interleave(A, 0)
                _, _, sgv = cnet(norm(Xv.reshape(len(vb) * A, TMAX, -1), m2), m2, ev.reshape(len(vb) * A, -1), stems=True)
                err = (sgv.float().view(len(vb), A, 3)[:, 0] - STG[vb]).abs().mean(0)
            cnet.train()
            rep.setdefault("stem gains error vs teacher, unseen (drums, bass, top)", []).append([round(float(v), 3) for v in err])
        rep.setdefault("gate after each round (moments, transitions)", []).append([g1, g2])
        dash.spark("gate: moments", g1, x=r + 1)
        dash.spark("gate: transitions", g2, x=r + 1)
        if (g1 + g2) / 2 > best_gate:                          # P3: keep the best HELD-OUT gate, not teacher agreement
            best_gate, gate_round = (g1 + g2) / 2, r + 1
            gate_state = {k: v.detach().clone() for k, v in cnet.state_dict().items()}
            torch.save({"state": gate_state, "mu": mu.cpu(), "sd": sd.cpu(), "F": FC, "ev": NEV, "joins": JOINS, "ne": NE,
                        "theta": prev_theta, "cooldown": COOLDOWN, "version": 3, "round": r + 1, "gate": [g1, g2], "stems": bool(w_stems)},
                       MODEL.replace(".pt", sfx + "_night_best.pt"))
        dash.feed(f"round {r + 1} done: gate moments {g1:.3f}, transitions {g2:.3f} (best so far: round {gate_round})")
        json.dump(rep, open(REPORT.replace(".json", sfx + "_night.json"), "w", encoding="utf-8"), indent=1)
        # 2026-12-11: plateau stop. No new best held-out gate in PATIENCE rounds -> stop; rounds are too slow to waste
        if PATIENCE and r + 1 - gate_round >= PATIENCE:
            rep["stopped on plateau after rounds"] = r + 1
            dash.feed(f"plateau: no better gate since round {gate_round}, stopping")
            break
    rep["library songs auditioned"] = len(seen)
    if gate_state is not None:
        cnet.load_state_dict(gate_state)
        rep["kept checkpoint (best held-out gate)"] = {"round": gate_round, "gate mean": round(best_gate, 3)}
    else:
        cnet.load_state_dict(best_state)
    cnet.eval()
    rep["best on unseen missions (last round's songs)"] = {"step": best_step, "unseen loss": round(best_vl, 3),
                                                          "uniform guess loss": round(float(np.log(A)), 3)}
    pv = scores(va_t)[0].argmax(1).cpu().numpy()
    rep["net train s"] = round(time.time() - t0, 1)
    rep["net picks the teachers' best move (unseen missions)"] = round(float((pv == best[va]).mean()), 3)
    rep["net picks within 10% of best (unseen)"] = round(float(np.mean(
        [S[i, p] >= S[i].max() - 0.1 * (S[i].max() - S[i].min()) for i, p in zip(va, pv)])), 3)
    rep["net's picks (unseen)"] = share(pv)
    rep["teachers' best (unseen)"] = share(best[va])

    # when to move: act only when the best move beats keep by theta, with a cooldown; theta set on unseen
    # missions so moves come about every target_s seconds
    sv_t, mvl = scores(va_t)
    sv = sv_t.cpu().numpy()
    margin = mvl.cpu().numpy()                                 # the net's "move now?" logit
    order = sorted(range(len(va)), key=lambda k: (moms[va[k]]["src"].split("@")[0], float(moms[va[k]]["src"].split("@")[1])))
    tsec = np.array([float(moms[va[k]]["src"].split("@")[1]) for k in order])
    rec = [moms[va[k]]["src"].split("@")[0] for k in order]
    mg, ev = margin[order], mv[np.array(va)[order]]
    span = sum(np.ptp(tsec[[i for i, r in enumerate(rec) if r == r0]]) + every_s for r0 in set(rec))

    def simulate(theta):
        acts, last = [], {}
        for i in range(len(mg)):
            if mg[i] > theta and tsec[i] - last.get(rec[i], -1e9) >= COOLDOWN:
                acts.append(i)
                last[rec[i]] = tsec[i]
        return acts
    lo_, hi_ = float(mg.min()) - 1, float(mg.max()) + 1
    for _ in range(40):
        th = (lo_ + hi_) / 2
        n_act = len(simulate(th))
        if n_act and span / n_act < target_s:
            lo_ = th
        else:
            hi_ = th
    theta = hi_
    nb_p = MODEL.replace(".pt", sfx + "_night_best.pt")      # the kept checkpoint gets ITS threshold (it had the old net's)
    if gate_state is not None and os.path.exists(nb_p):
        ck_ = torch.load(nb_p, weights_only=False)
        ck_["theta"] = float(theta)
        torch.save(ck_, nb_p)
    acts = simulate(theta)
    rep["when to move (unseen missions)"] = {
        "threshold": round(theta, 3), "cooldown s": COOLDOWN, "target: a move every s": target_s,
        "a move every s": round(span / max(1, len(acts)), 1),
        "move-now output vs game calls (AUC, 0.5 = chance)": round(float(((margin[mv[va]][:, None] > margin[~mv[va]][None]).mean())), 3) if mv[va].any() and (~mv[va]).any() else None,
        "moves that land where the game calls for one": round(float(ev[acts].mean()), 3) if acts else 0.0,
        "share of decisions where the game calls for one (chance)": round(float(ev.mean()), 3),
        "what it plays when it moves": share(np.array([int(sv[order[i]][1:].argmax()) + 1 for i in acts], int)) if acts else {}}

    # 6. gate
    dash.phase("gate", detail="held-out moments you rated, never trained on")

    def pair_acc(score):
        ok = n = 0
        top = []
        for mo in sorted(gate):
            ids = by[mo]
            s = score[ids]
            for a in range(len(ids)):
                for b in range(len(ids)):
                    if y[ids[a]] > y[ids[b]] + 0.3:
                        n += 1
                        ok += s[a] > s[b]
            top.append(y[ids[int(np.argmax(s))]])
        return round(ok / max(1, n), 3), round(float(np.mean(top)), 3), n, int(ok), [float(t) for t in top]
    with torch.no_grad():
        sc_net = np.concatenate([cnet(norm(Dx[k:k + 128], Dm[k:k + 128]), Dm[k:k + 128], De[k:k + 128]).float().cpu().numpy()
                                 for k in range(0, len(Dx), 128)])
        DJx = DJ["x"].cuda()
        sc_j = np.concatenate([judge(DJx[k:k + 128], Dm[k:k + 128]).cpu().numpy() for k in range(0, len(Dx), 128)])
        del DJx
    keep_first = np.array([1.0 if k == "keep" else 0.0 for k in D["kind"]]) + np.random.default_rng(0).random(len(y)) * 1e-3
    rnd = np.random.default_rng(1).random(len(y))
    g_net, g_j, g_keep, g_rnd = pair_acc(sc_net), pair_acc(sc_j), pair_acc(keep_first), pair_acc(rnd)
    avg = round(float(np.mean([np.mean(y[by[mo]]) for mo in gate])), 3)
    rep["gate"] = {"moments": len(gate), "rated pairs": g_net[2],
                   "Conductor net: pairs ordered like you": g_net[0], "Conductor net: your rating of its pick": g_net[1],
                   "judge alone: pairs": g_j[0], "judge alone: rating of pick": g_j[1],
                   "always keep: pairs": g_keep[0], "always keep: rating of pick": g_keep[1],
                   "random: pairs": g_rnd[0], "average option rating": avg}
    rep["gate raw"] = {nm: {"ok": g[3], "n": g[2], "top": g[4]} for nm, g in (("net", g_net), ("judge", g_j), ("keep", g_keep), ("random", g_rnd))}
    rep["gate raw"]["avg"] = [float(np.mean(y[by[mo]])) for mo in sorted(gate)]
    rep["gate"]["passes (beats always-keep and random on both)"] = bool(
        g_net[0] > max(g_keep[0], g_rnd[0]) and g_net[1] > max(g_keep[1], avg))
    with torch.no_grad():
        qs = torch.cat([cnet(norm(Qx[k:k + 256], Qm[k:k + 256]), Qm[k:k + 256], Qe[k:k + 256]).float() for k in range(0, len(Qx), 256)])
    rep["gate 2: transitions you rated (test half, never trained on)"] = {
        "human pairs": int(len(q_te)), "Conductor net: pairs ordered like you": round(float((qs[q_te[:, 0]] > qs[q_te[:, 1]]).float().mean()), 3),
        "song-match teacher alone": qacc(q_te), "chance": 0.5}
    dash.gate(rep["gate"])
    g2 = rep["gate 2: transitions you rated (test half, never trained on)"]
    dash.stage(sub="scored on things you rated that it never trained on",
               bars_title="pairs ordered like you",
               bars=[("net: moments", g_net[0], f"{100 * g_net[0]:.0f}%"), ("judge alone", g_j[0], f"{100 * g_j[0]:.0f}%"),
                     ("always keep", g_keep[0], f"{100 * g_keep[0]:.0f}%"), ("random", g_rnd[0], f"{100 * g_rnd[0]:.0f}%"),
                     ("net: transitions", g2["Conductor net: pairs ordered like you"], f"{100 * g2['Conductor net: pairs ordered like you']:.0f}%"),
                     ("song-match teacher", g2["song-match teacher alone"], f"{100 * g2['song-match teacher alone']:.0f}%")])
    dash.feed(f"gate {'PASSED' if rep['gate']['passes (beats always-keep and random on both)'] else 'failed'}: "
              f"net {g_net[0]:.3f} pairs on {g_net[2]} rated pairs")
    rep["total s"] = round(time.time() - t_start, 1)
    os.makedirs(os.path.dirname(MODEL), exist_ok=True)
    torch.save({"state": cnet.state_dict(), "mu": mu.cpu(), "sd": sd.cpu(), "F": FC, "ev": NEV, "joins": JOINS, "ne": NE,
                "theta": theta, "cooldown": COOLDOWN, "version": 3, "stems": bool(w_stems)},
               os.environ.get("CONDUCTOR_OUT_MODEL") or MODEL.replace(".pt", sfx + ".pt"))   # set: the live file stays untouched
    json.dump(rep, open(REPORT.replace(".json", sfx + ".json"), "w", encoding="utf-8"), indent=1)
    dash.done()
    R.clear()
    del Gm, Dx, Dm, De, cnet, judges, DJ
    release(G)
    print(f"free VRAM after: {free_mb()} MB", flush=True)
    return rep


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    a = sys.argv[1:]
    from .gpu import job
    if a and a[0] == "maps":
        with job("conductor_net maps", need_mb=4000):
            print(len(level_maps()), "songs mapped")
    elif a and a[0] == "run":
        n = None if len(a) < 2 or a[1] == "all" else int(a[1])
        with job("conductor_net run", need_mb=8000):
            print(json.dumps(run(n, int(a[2]) if len(a) > 2 else 5, int(a[3]) if len(a) > 3 else 4000,
                                 copies=int(a[4]) if len(a) > 4 else 4, every_s=float(a[5]) if len(a) > 5 else 2.0,
                                 fold=None if len(a) <= 6 or a[6] == "-" else int(a[6]),
                                 rounds=int(a[7]) if len(a) > 7 else 1,
                                 polite={"polite": True, "full": False, "live": "live"}.get(a[8]) if len(a) > 8 else None), indent=1))
