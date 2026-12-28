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
# 2026-12-16 playback mechanics. Both default off: the live net was trained without them.
# BLEND_LEAD (s): a move switches on the first bar line at least this far ahead, so the player has time to decide, load
# and build the blend. At 0 the switch is the very next bar line; the live player then moved 53% of blends a bar or more
# later (action logs 2026-12-15, 565 blends) - not the move that was rendered and scored. 2.5 s covers 96% of them.
BLEND_LEAD = float(os.environ.get("CONDUCTOR_BLEND_LEAD", "0") or 0)
# CUT_BLEND: one more move, on offer only while a blend is still playing - "land now": on the next bar line go straight
# to the part the blend is heading for, with a short fade. Nothing says when to use it; the net scores it like any move.
CUT_BLEND = os.environ.get("CONDUCTOR_CUT_BLEND", "0") == "1"
CUT_LABEL = "land now"
# 2026-12-21 (CONDUCTOR_WAY_OUT=1): a move that leaves a running blend for a part of the other kind than the one
# it lands on (way_out). User, on four rendered examples: the quick hop, "the point that we do that in the song" must make sense.
WAY_OUT = os.environ.get("CONDUCTOR_WAY_OUT", "0") == "1"
TRACK_BLEND = CUT_BLEND or WAY_OUT             # the live director keeps note of its running blend
N_CUT = int(CUT_BLEND) + int(WAY_OUT)
CUT_MAX_S = 20.0                              # the longest blend the player builds (see candidates: 19.9)
NE_BASE = NE
if os.environ.get("CONDUCTOR_FREE", "0") == "1":   # 2026-12-13: + what kind of part plays and where a move lands (feedback.table)
    from .feedback import N as _NFB
    NE = NE_BASE + _NFB
from . import fight as FT, net_ear as NH      # 2026-12-25: CONDUCTOR_REAL_FIGHT (a fight is what happens to the player), CONDUCTOR_NET_EAR (it hears the joins)
if NH.ON:
    NE += NH.NCOL                             # the very last ones: what it heard in each join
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
    foe = FT.near(m) / 30.0 if FT.ON else g[:, 10]
    return bool(foe[d:d + int(4 / TICK)].max() - foe[d - int(4 / TICK):d].mean() >= 0.3)


def pad_e(e, ne: int):
    """Clips without a song history / move table: not due, nothing known of the parts."""
    import torch
    if e.shape[-1] < NE_BASE <= ne:
        e = torch.cat([e, torch.full((*e.shape[:-1], NE_BASE - e.shape[-1]), DUE_NONE, device=e.device)], -1)
    return torch.nn.functional.pad(e, (0, ne - e.shape[-1])) if e.shape[-1] < ne else e[..., :ne]


def with_ear(e, zh, ne: int):
    """e_rows plus what the net heard in each join (net_ear.hear; None: this net has no hearing), always its last columns"""
    import torch
    return e if zh is None else torch.cat([pad_e(e, ne)[:, :ne - zh.shape[1]], zh], 1)


def e_rows(m, cands, ne: int) -> np.ndarray:
    """(moves, ne): the net's inputs about each move besides its sound."""
    ex = [due_feat(m)] if ne > 5 else []
    e = np.array([match(m["key"], c[5]) + ex for c in cands], np.float32)
    if ne > NE_BASE:
        from . import feedback as FB
        e = np.concatenate([e, FB.table(m, cands)], 1)
    return e[:, :ne]                                          # a net from before the newest columns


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
    from .gpu import device
    out = torch.load(PROFILES, weights_only=False) if os.path.exists(PROFILES) else {}
    new = {p[:-4]: song_profile(torch.from_numpy(np.load(os.path.join(MEL_DIR, p))).to(device()).float())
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
        for p in sorted(os.listdir(MEL_DIR)):                                        # (Linux lists in no order: other dice)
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
def dense_moments(miss, every_s: float = 2.0, at=None):
    """Every every_s seconds of each replayed mission where a song is playing: the game strip and the timeline
    that played before the decision (song changes and section jumps are rendered, not skipped).
    at = {recording: [row index]}: exactly these rows instead (a rollout's own decisions); the cache file is then
    neither read nor written."""
    from ..moments import _strip, PRE_S, POST_S, STEP
    from . import tiers as TI
    sig = (every_s, [(n, len(r)) for n, r in miss], "song_s", "tg") + ((("tiers", TI.VERSION),) if TI.ON else ())
    if os.environ.get("CONDUCTOR_MARKS", "0") == "1" or os.environ.get("CONDUCTOR_KILL_MOMENTS", "0") == "1":
        from . import mark_reward as MR                       # the user's marks add game moments (and so decisions)
        sig += ("marks", os.environ.get("CONDUCTOR_KILL_MOMENTS", "0"), MR.signature() if MR.ON else "")
        if os.environ.get("CONDUCTOR_KILL_STANDOUT", "0") == "1":
            from ..reflex import STAND_S, STAND_LESSER
            sig += ("standout", STAND_S, STAND_LESSER)
    if os.environ.get("CONDUCTOR_HORDE_COUNT", "0") == "1":
        from ..reflex import BEATEN_S, horde_of
        sig += ("horde 2", BEATEN_S, str(sorted(horde_of().items())))
    if at is None and os.path.exists(DENSE):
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
        idx = list(range(a + 1, len(rows) - b - 1, max(1, int(round(every_s / STEP)))))
        if TI.ON:                                             # 2026-12-14: + a decision just after every game moment (live
            tl = TI.timeline(name)                            # decides at once when one happens)
            ts = np.array([q["t"] for q in rows], np.float64)
            extra = {int(np.searchsorted(ts, x + 0.6)) for x, _, _ in tl}
            idx = sorted(set(idx) | {i for i in extra if a + 1 <= i < len(rows) - b - 1})
        if at is not None:
            idx = sorted(i for i in at[name] if a + 1 <= i < len(rows) - b - 1)
        for i in idx:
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
                        "pdec": cur["at"] + (DEC - cur["t0"]), "src": f"{name}@{r['t']:.0f}", "tg": float(r["t"]), "rid": len(out), "song_s": float(r["t"] - since[i]),
                        "changes": len(segs) - 1})
            if TI.ON:
                out[-1]["mo"] = TI.recent(tl, float(r["t"]))
    if at is None:
        pickle.dump((sig, out), open(DENSE, "wb"))
    return out


# 2026-12-11 user: "reward the reaction stuff with anything to do with the DJ mixing - breakdowns, removing drums ...
# take parts of the same song and play around with them". Stem moves on the bar grid: a stem drops out exactly on a
# downbeat and slams back on the downbeat L bars later. Opt-in (CONDUCTOR_DJ_STEMS=1) until the live player can move
# drums on their own (it mixes top vs drums+bass today).
DJ_STEMS = os.environ.get("CONDUCTOR_DJ_STEMS", "0") == "1"
# 2026-12-15 audit: the react teacher called DJ stem cuts "THE reaction" - against the full clean song (G1). Pass 18: off.
REACT_STEMS = os.environ.get("CONDUCTOR_REACT_STEMS", "1") == "1"
DJ_KINDS = (("drums out", ("drums",)), ("melody only", ("drums", "bass")), ("beat only", ("top",)),
            ("drums build", ("top", "bass")))
DJ_LAYER = {"drums out": "drums out (pulled back)", "melody only": "melody only (pulled back)",   # names the judge's
            "beat only": "drums + bass only", "drums build": "drums build"}                        # layer encoding knows
RCACHE = os.path.join(HERE, "cache", "nn", "rcache")
RCACHE_V = 2                               # 2: + the music-out moves (2026-12-15)
# 2026-12-15 audit: the target's sharpness. 3.0 turned the summed points (5-30) into a one-hot of the rules and left the judge
# (about 1 unit wide) only the ties; pass 18 uses 1.0 with W_FB 0.4 so your ratings lead and the points steer.
TGT_T = float(os.environ.get("CONDUCTOR_TGT_T", "3.0"))
# pass 18: a fresh draw of library songs per pass (the move list was seeded the same every pass: the same 5 songs per moment)
SONG_SEED = int(os.environ.get("CONDUCTOR_SONG_SEED", "0"))
STEP_PATIENCE = int(os.environ.get("CONDUCTOR_STEP_PATIENCE", "3"))   # checks (200 steps each) with no real gain
MIN_GAIN = float(os.environ.get("CONDUCTOR_MIN_GAIN", "0.01"))          # "real" = unseen loss 1% lower
MIN_STEPS = int(os.environ.get("CONDUCTOR_MIN_STEPS", "600"))
STOP_FILE = os.path.join(HERE, "cache", "nn", "STOP_TRAINING")   # touch it: training ends, evaluation runs
RCACHE_KEEP = int(os.environ.get("CONDUCTOR_RCACHE_KEEP", "3"))
DJ_BARS = (1, 2, 4)                       # 2026-12-11 move catalogue: drums-out runs median 1.5 bars, p75 4.4
# 2026-12-15 audit: the app's silent rests (a rule) became a move the net can pick - all stems out for 4 or 8 bars, again
# if it wants to stay out. Its reward: feedback "a long calm stretch with nobody near may rest".
REST_BARS = ((4, 8) + ((16,) if os.environ.get("CONDUCTOR_REST_LONG", "0") == "1" else ())) if os.environ.get("CONDUCTOR_REST_MOVES", "0") == "1" else ()
# 2026-12-18: CONDUCTOR_REST_LONG adds 16 bars (the marked "no music" stretches run 8-26 s). One owner: the net's own
# switch file (models/<net>.env.json). A net trained with it carries it there and the game then offers the 16-bar rest too
# (passes 20 and 21 do); nn/preflight.py checks a training run's switches against the file it writes.
N_DJ = (len(DJ_KINDS) * len(DJ_BARS) + len(REST_BARS)) if DJ_STEMS else 0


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
    for L in REST_BARS:                                   # music out: silence on the bar, back in on a later bar
        if len(nxt) > L:
            t0, t1 = DEC + nxt[0] - p, DEC + nxt[L] - p
        else:
            t0, t1 = DEC + 0.5, DEC + 0.5 + 2.0 * L
        g = {s_: [(-1.0, 1.0), (t0 - 0.5, 1.0), (t0 + 0.02, 0.0), (t1 - 0.02, 0.0), (t1 + 1.5, 1.0), (1e4, 1.0)]
             for s_ in ("top", "drums", "bass")}
        out.append((f"dj: music out {L} bars", {"kind": "silent", "layers": [{"name": "music out", "t0": t0, "t1": t1}]}, t0, g))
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
    due = m.get("song_s", 0.0) - meta["len"] if meta is not None else -1e9
    if AH.LP.STUCK and float(m.get("stretch_s", 0.0) or 0.0) > AH.LP.STRETCH_S:     # 2026-12-22: an intense stretch gone round twice
        from . import gpu_routes as GR
        st = GR.struct().get(m["key"])
        if st is not None and GR.role_at(st, float(m["pdec"])) in AH.LP.UP_ROLES:
            due = max(due, AH.LP.stuck_due(m["stretch_s"]))
    return due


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


def horde_on(m) -> bool:
    """A real horde or a boss, not a skirmish: 8+ enemies near on average over the last 4 s. (The crowd level can't tell:
    it is relative, 4 enemies can read as a full crowd.)"""
    from . import gpu_routes as GR
    if not (GR.BIG or GR.FREE):
        return False
    g = (FT.near(m) / 30.0 if FT.ON else m["game"][:, 10])[max(0, int((DEC - 4.0) / TICK)):int(DEC / TICK)]
    return boss_now(m) or len(g) > 0 and float(g.mean()) * 30.0 >= 8.0


def needs_peak(m) -> bool:
    """A boss is up and the music isn't in one of the song's peak parts (or leaves it within 2 s)."""
    from . import gpu_routes as GR
    return boss_now(m) and not (GR.at_peak(m["key"], m["pdec"]) and GR.at_peak(m["key"], m["pdec"] + 2.0))


def misfit(m):
    """"hot" / "calm": the kind of music the game needs now and this song has nowhere in it; None = it can deal with it.
    hot: a real crowd for 4 s (or a boss). calm: nothing much for 10 s, and the song has had its 45 s."""
    from . import gpu_routes as GR
    if not (GR.FIT or GR.FREE) or m["key"] not in GR.struct():
        return None
    if (boss_now(m) or past_level(m, 4.0) >= 2.0) and not GR.parts(m["key"], True, horde_on(m)):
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
    if (GR.BOSS or GR.FREE) and needs_peak(m):                              # a boss and no peak playing: its own music may come in
        return True
    if misfit(m):                                              # nothing in this song fits what's going on
        return True
    if EARLY_S and m.get("song_s", 0.0) >= EARLY_S and abs(level_shift(m)) >= SURGE:
        return True
    return surge(m) and m.get("song_s", 0.0) >= MIN_SONG_S


def blend_running(m):
    """{"at": song time of the part the running blend lands on}, or None when no blend is playing at the decision.
    Live: the director says so (m["blend"]: the blend it started, once the player has switched onto it and until it lands).
    Recorded moments have no such note, and their timeline is one song segment after another - the old song's layers
    under a blend are not in it. There a blend counts as running when the timeline looks as a lead-in blend does while
    it plays: the segment playing now began at a switch inside the strip (the segment before it ends where this one
    starts), it came in between two part starts of its song (not on one), 0.5 to CUT_MAX_S s before the next part start,
    and that part start is still ahead. The landing is that part start."""
    if "blend" in m:
        return m["blend"] or None
    pre, cur = m["pre"], m["cur"]
    if not pre or cur["t0"] <= 0.0 or abs(float(pre[-1]["t1"]) - float(cur["t0"])) > 0.3:
        return None
    from . import gpu_routes as GR
    st = GR.struct().get(m["key"])
    if st is None:
        return None
    e = float(cur["at"])
    starts = [float(s[0]) for s in st["sec"]]
    if any(abs(e - s0) < 0.5 for s0 in starts):
        return None
    nxt = next((s0 for s0 in starts if s0 > e), None)
    if nxt is None or nxt - e > CUT_MAX_S or nxt <= m["pdec"]:
        return None
    return {"at": nxt}


def land_now(m, meta_k, pre, cur):
    """The one "land now" slot (CUT_BLEND): out of the running blend on the playing song's next bar line (0.6 s ahead at
    least, as its jump points), straight to the blend's landing with a 0.3 s fade - a seam jump the player already does.
    No blend playing, or one that lands within a bar anyway: a "stays" row, so every moment has the same list."""
    stay = lambda why: (f"{CUT_LABEL} ({why}, stays)", pre + [dict(cur, t1=1e4)], {"kind": "keep", "steps": [], "layers": []},
                        [0.0, DEC], DEC, None, CUT_LABEL)
    b = blend_running(m)
    if b is None:
        return stay("no blend playing")
    p, rate = m["pdec"], float(cur.get("rate", 1.0))
    tc = DEC + _next_db(meta_k, p, 0.6) / rate
    bar = float(np.median(np.diff(meta_k["db"]))) if meta_k is not None and len(meta_k["db"]) > 8 else 2.0
    to = float(b["at"])
    if to - (p + (tc - DEC) * rate) < 0.9 * bar:
        return stay("the blend lands here")
    from . import gpu_routes as GR
    role = GR.role_at(GR.struct()[m["key"]], to) if m["key"] in GR.struct() else ""
    segs = [dict(cur, t1=tc, fade_out=0.3), {"key": m["key"], "t0": tc, "t1": 1e4, "at": to, "fade_in": 0.3}]
    return (f"{CUT_LABEL} -> @{to:.0f}s {role}".rstrip(), pre + segs,
            {"kind": "cutmix", "steps": [1], "layers": [{"name": "blend", "t0": tc - 0.3, "t1": tc + 0.3}]},
            [0.0, tc], tc, m["key"], CUT_LABEL)


GRID_TOL = 0.12           # s: a part's start this close to a bar line is on it (14 % of the intense parts' starts are not)


def hop_out_at(st, start: float, p: float, land: float, ahead: float = 0.6):
    """Song time of the next bar line of a running blend, counted in whole bars from where it began (a song's marked bar lines
    can slip by a beat or two on the way), at least `ahead` s from p and not after the landing; or None."""
    db, bt = np.asarray(st["db"], np.float64), np.asarray(st["beats"], np.float64)
    if len(db) < 9 or len(bt) < 9:
        return None
    d = np.diff(db)
    near = d[max(0, int(np.searchsorted(db, start)) - 8):int(np.searchsorted(db, start)) + 8]
    bar, t0 = float(np.median(near if len(near) else d)), float(bt[np.argmin(np.abs(bt - start))])
    if abs(t0 - start) > 0.25:
        t0 = start
    n = int(np.ceil((p + ahead - t0) / bar - 1e-6))
    x = t0 + max(1, n) * bar
    b = float(bt[np.argmin(np.abs(bt - x))])
    x = b if abs(b - x) <= GRID_TOL else x
    return x if x <= land + 0.3 * bar else None


def hop_in_at(key: str, hot: bool, p: float, boss: bool = False) -> list:
    """Starts of this song's parts to hop to, only those exactly on a bar line, with 12 s or more of the part ahead."""
    from . import gpu_routes as GR
    st = GR.struct()[key]
    db, out = np.asarray(st["db"], np.float64), []
    for a, b, role, _ in st["sec"]:
        if role not in (("horde", "peak") if hot else ("explore", "bridge")) or b - a < 12.0 or abs(a - p) < 6.0 or not len(db):
            continue
        x = float(db[np.argmin(np.abs(db - a))])
        if abs(x - a) <= GRID_TOL and (not boss or GR.at_peak(key, x + 0.05)):
            out.append(x)
    return out


def way_out(m, pre, cur):
    """The way-out slot: a quick hop (0.3 s) out of the running blend, to an intense part when it lands on a calm one or a build,
    to a calm part when it lands on an intense one: the closest one to where the blend was going."""
    from . import gpu_routes as GR
    stay = lambda why: (f"{CUT_LABEL} way out ({why}, stays)", pre + [dict(cur, t1=1e4)], {"kind": "keep", "steps": [], "layers": []},
                        [0.0, DEC], DEC, None, CUT_LABEL)
    b, st = blend_running(m), GR.struct().get(m["key"])
    if b is None or st is None:
        return stay("no blend playing")
    p, rate, to = float(m["pdec"]), float(cur.get("rate", 1.0) or 1.0), float(b["at"])
    hot = GR.role_at(st, to + 0.05) not in ("skirmish", "horde", "peak")
    if hot is False and GR.role_at(st, to + 0.05) == "skirmish":
        return stay("the blend lands on a skirmish part")
    if hot and m.get("hub"):
        return stay("the hub")
    x = hop_out_at(st, float(cur["at"]), p, to)
    if x is None:
        return stay("the blend lands here")
    tg = hop_in_at(m["key"], hot, p, hot and boss_now(m))
    if not tg:
        return stay("no part starts on a bar line")
    left = {t: next((b_ - t for a_, b_, _, _ in st["sec"] if a_ <= t + 0.3 < b_), 0.0) for t in tg}
    t_in = min(tg, key=lambda t: (left[t] < 18.0, abs(t - to)))    # the closest one, a long part first (2026-12-21 user: the four liked)
    tc = DEC + (x - p) / rate
    segs = [dict(cur, t1=tc, fade_out=0.3), {"key": m["key"], "t0": tc, "t1": 1e4, "at": t_in, "fade_in": 0.3}]
    return (f"{CUT_LABEL} way out -> @{t_in:.0f}s {GR.role_at(st, t_in + 0.05)}", pre + segs,
            {"kind": "cutmix", "steps": [1], "layers": [{"name": "blend", "t0": tc - 0.3, "t1": tc + 0.3}]},
            [0.0, tc], tc, m["key"], CUT_LABEL)


def _hub_landing(key: str, segs, ct: float) -> bool:
    """An in-song move of the list lands on an explore / bridge part ("stays" rows do not land)."""
    from . import gpu_routes as GR
    land = next((s for s in reversed(segs[1:]) if s.get("t1", 0) >= 1e3), None)
    st = GR.struct().get(key)
    return land is None or st is None or         GR.role_at(st, float(land["at"]) + (float(ct) - float(land["t0"])) * float(land.get("rate", 1.0)) + 0.05) in AH.LP.CALM_ROLES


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
    hub = AH.LP.HUB_MOVES and bool(m.get("hub"))  # 2026-12-21 pass 25 (CONDUCTOR_HUB_MOVES): calm songs, calm landings only
    tj = DEC + _next_db(ma, p, BLEND_LEAD)        # the switch: the next bar line the player can still make
    if DJ_STEMS:                                  # 2026-12-11 user: react by playing with the song's own parts
        out += [(nm, pre + [dict(cur, t1=1e4, gains=g)], route, [0.0, t0], t0, None, "stem remix")
                for nm, route, t0, g in dj_stems(ma, p)]
    # 2026-12-15 audit: the stem-room check that swapped stem moves for "stays" is gone - the net scores them all
    # 2026-12-09 user: react inside the current song - but only through the song's real jump points (near-seamless,
    # on phrase lines, alike-sounding sections) and its own build-ups / bridges, as the live director does.
    from . import gpu_routes as GR
    boss = GR.BOSS and boss_now(m)
    fight = GR.FIGHT and not boss and fight_on(m)           # every landing is an intense part; builds are for lulls
    big = GR.BIG and horde_on(m)                                       # a horde: skirmish parts are not intense enough
    big_in = big and bool(GR.parts(m["key"], True, True))   # ... inside a song that has nothing bigger they beat a calm part
    for name, segs, ct, lab in GR.in_song(cur, m["key"], p, tj, N_JUMP, N_LEAD, rng, boss=boss,
                                           fight=fight and bool(GR.parts(m["key"], True, big_in)), big=big_in):
        if hub and not _hub_landing(m["key"], segs, ct):
            segs, ct, name = [dict(cur, t1=1e4)], DEC, f"{lab} (not into a calm part, stays)"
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
        if GR.FREE:                                            # always one of each: its biggest part, a calmer one, this one again
            tgts[0] = ("hot", GR.fight_landing(m["key"], rng, p, True) or GR.fight_landing(m["key"], rng, p) or tgts[0][1])
        hub_in = [t for t in GR.parts(m["key"], False) if abs(t - p) >= 6.0] if hub else []
        if hub:
            tgts = [(tag, GR.fit_landing(m["key"], rng, False) if hub_in else None) for tag, _ in tgts]
        if boss:
            tgts = [(tag, GR.peak_landing(m["key"], rng, p)) for tag, _ in tgts]
        hot_ = fight and GR.fight_landing(m["key"], rng, p, big_in) is not None
        if hot_:
            tgts = [("hot", GR.fight_landing(m["key"], rng, p, big_in)) for _ in tgts]
        if GR.SEAMLESS:                                        # of the parts that fit, one whose beat locks to this one
            far = lambda t: t if t is not None and abs(t - p) >= 6.0 else None
            draw = {tag: (lambda up=up: far(GR.peak_landing(m["key"], rng, p) if boss else GR.landing(m["key"], rng, up=up)))
                    for tag, up in (("hot", True), ("calm", False), ("loop", None))}
            if GR.FREE:
                draw["hot"] = lambda: far(GR.fight_landing(m["key"], rng, p, True) or GR.fight_landing(m["key"], rng, p)
                                          or GR.landing(m["key"], rng, up=True))
            if hot_:
                draw["hot"] = lambda: GR.fight_landing(m["key"], rng, p, big_in)
            if hub:
                draw = {tag: (lambda: far(GR.fit_landing(m["key"], rng, False)) if hub_in else None) for tag in draw}
            pA = p + (tj - DEC) * cur.get("rate", 1.0)
            tgts = [(tag, t if t is not None and far(t) is not None and not boss and tag == "loop" and
                     GR.locks8(m["key"], pA, m["key"], t)
                     else GR.locking(m["key"], pA, m["key"], draw[tag]) or t) for tag, t in tgts]
        for tag, t_in in tgts:
            if hub:
                t_in = t_in if t_in is not None and abs(t_in - p) >= 6.0 else None
            elif not boss and (t_in is None or abs(t_in - p) < 6.0):
                t_in = GR.fight_landing(m["key"], rng, p, big_in) if hot_ else GR.landing(m["key"], rng)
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
    if hub:
        from .feedback import calm_song
        pool = [k for k in pool if calm_song(k) and GR.parts(k, False)] or pool   # (a playlist with no calm song: as before)
        pool = pool * (1 + (k_songs - 1) // max(1, len(pool)))
    if boss:
        pool = [k for k in pool if GR.boss_song(k)] or [k for k in pool if GR.peaks(k)] or pool
        pool = pool * (1 + (k_songs - 1) // max(1, len(pool)))     # a short list: the same songs, other peaks
    need = None if boss or GR.FREE else misfit(m)                          # this song can't do it: only songs that can, at that part
    if need:
        fits_ = [k for k in pool if GR.parts(k, need == "hot", big)]
        need = need if fits_ else None
        if need:
            pool = fits_ * (1 + (k_songs - 1) // len(fits_))
    if fight and not need:                                      # a new song in a fight: one with an intense part, there
        hots = [k for k in pool if GR.parts(k, True, big)]
        need, pool = ("hot", hots) if len(hots) >= k_songs else (None, pool)
    land_in = (lambda k: GR.peak_landing(k, rng)) if boss else (lambda k: GR.fight_landing(k, rng, big=big)) if need == "hot" and (fight or big) else (lambda k: GR.fit_landing(k, rng, need == "hot")) if need else \
        (lambda k: GR.landing(k, rng))
    hurry = boss or surge(m)
    songs = rng.sample(pool, min(k_songs * (4 if GR.SEAMLESS else 1), len(pool)))
    if GR.SEAMLESS and len(songs) > k_songs and m["key"] in GR.struct():   # half the slots: songs whose beat can lock to
        ta_ = p + (tj - DEC) * cur.get("rate", 1.0)                         # this one here, when there are any
        fit = [k for k in songs if (t_ := GR.locking(m["key"], ta_, k, lambda: land_in(k), 4)) is not None
               and GR.locks8(m["key"], ta_, k, t_)][:(k_songs + 1) // 2]
        songs = (fit + [k for k in songs if k not in fit])[:k_songs]
    # no rule picks the songs: the list always holds big parts, a skirmish one, a calm one and one of any kind. The net chooses.
    kinds = [None] * len(songs)
    if GR.FREE:
        ways = (("big", lambda k: GR.fight_landing(k, rng, None, True), lambda k: GR.parts(k, True, True)),
                ("calm", lambda k: GR.fit_landing(k, rng, False), lambda k: GR.parts(k, False)),
                ("big", lambda k: GR.fight_landing(k, rng, None, True), lambda k: GR.parts(k, True, True)),
                ("skirmish", lambda k: GR.fit_landing(k, rng, True), lambda k: GR.parts(k, True)),
                ("any", lambda k: GR.landing(k, rng), lambda k: True))
        if hub:
            ways = (("calm", lambda k: GR.fit_landing(k, rng, False), lambda k: GR.parts(k, False)),)
        order = rng.sample(pool, min(24, len(pool)))
        songs, kinds, ta_ = [], [], p + (tj - DEC) * cur.get("rate", 1.0)
        for j_ in range(k_songs):
            _, way, has = ways[j_ % len(ways)]
            some = [k for k in order if k not in songs and has(k)][:4] or [k for k in order if k not in songs][:1] or pool[:1]
            lock = next((k for k in some if m["key"] in GR.struct() and (t_ := GR.locking(m["key"], ta_, k, lambda: way(k), 3)) is not None
                         and GR.locks8(m["key"], ta_, k, t_)), None)      # a song whose beat can lock to this one, if there is one
            songs.append(lock or some[0])
            kinds.append(way)
    for kb, way in zip(songs, kinds):
        draw_b = (lambda: way(kb)) if way else (lambda: land_in(kb))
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
    if CUT_BLEND:
        out.append(land_now(m, ma, pre, cur))
    if WAY_OUT:
        out.append(way_out(m, pre, cur))
    from . import tiers as TI                    # 2026-12-14 user: quick answers to single moments - layers and inserts
    if TI.ON:
        out += TI.moves(m, rng)
    return out


# 2026-12-13 user: "if we spent 40 minutes doing something, we shouldn't have to redo the full stack": the move list and
# the half-done renders are kept on disk too (the judges and finished renders already were).
def _digest(h, obj):
    """Feed obj into h by value (the pickler's memo depends on which objects happen to be shared; fast mode has none)."""
    class W:
        write = staticmethod(h.update)
    pk = pickle.Pickler(W, protocol=4)
    pk.fast = True
    pk.dump(obj)


def same_rows(objs):
    """(first index of every different object, for each object which of those it is), by value (as _digest pickles)."""
    import io
    at, first, inv = {}, [], []
    for i, o in enumerate(objs):
        b = io.BytesIO()
        pk = pickle.Pickler(b, protocol=4)
        pk.fast = True
        pk.dump(o)
        j = at.setdefault(b.getvalue(), len(first))
        if j == len(first):
            first.append(i)
        inv.append(j)
    return first, inv


# switches that only change scoring / learning, checks or the live player: the move list does not depend on them
KEY_SKIP = ("FIT_CURVE", "CKPT", "DEDUP", "DRY", "W_", "OUT_", "DEADLINE", "PATIENCE", "NB_", "HEADROOM", "RCACHE", "STEP_", "MIN_", "JUDGE", "EV", "MODEL", "TOP_",
            "STEMS_", "FORE", "INIT", "FB", "STAKE", "TGT_", "REACT_",
            # 2026-12-19 training fix: the "move now" output, checks, the scoreboard, rounds, the live director's seed and
            # recent-songs file, the forced music-back test, the airlock inputs, the player's rest clipping
            "MOVE_NOW", "CHECKS_", "SCOREBOARD", "ROUND", "DIRECTOR_", "NET_RECENT", "BACK_TEST", "AIRLOCK", "REST_NOCLIP",
            # 2026-12-20 pass 24: the ahead stake, the teacher check's limit, the hub share and the hub skip
            "AHEAD_WEIGHT", "AHEAD_TEACHER_MAX", "HUB_SHARE", "SKIP_HUB",
            "HIT_WEIGHT",                                     # 2026-12-21: how often "just hit, and tempted again" is drawn
            "NET_EAR",                                        # 2026-12-25: what it hears of the moves, not which there are
            "CLASH",                                          # 2026-12-26: nn/clash.py reads the moment as before while the list is made
            "KNOWN",                                          # 2026-12-27: what the teachers may read (nn/known.py), not the moves
            "KEEP_LAST")                                      # 2026-12-22: which weights are kept


def _moves_key(k_songs: int, r: int) -> str:
    """Everything the move list is made from: its code, the move switches, the missions and the songs."""
    import glob
    import hashlib
    from . import gpu_routes as GR
    here = os.path.dirname(os.path.abspath(__file__))
    src = open(os.path.abspath(__file__), encoding="utf-8").read()
    src = src[:src.index("\ndef _digest(")].replace("\r", "") + src[src.index("\ndef _route_of("):src.index("\ndef _seam_net(")]
    h = hashlib.sha1(src.encode())
    for f in [os.path.join(here, n) for n in ("gpu_routes.py", "stem_room.py", "beatlock.py", "selftrain.py")] + \
            [os.path.join(os.path.dirname(here), "routes.py")] + \
            ([os.path.join(here, "state_in.py")] if SI.ON or SI.MUSIC_BACK or SI.JUMP_BLEND else []) + \
            ([os.path.join(here, "ahead.py")] if AH.ON else []) + \
            ([os.path.join(here, "heard.py")] if AH.HD.ON else []) + \
            ([os.path.join(here, "more_blends.py")] if MB.ON else []) + \
            ([os.path.join(here, "fight.py")] if FT.ON else []) + \
            ([os.path.join(here, "loops.py")] if AH.LP.ON or AH.LP.HUB_MOVES else []):   # (off: the list is candidates' own)
        if os.path.exists(f):
            h.update(open(f, "rb").read())
    if AH.LP.ON or AH.LP.HUB_MOVES:                       # the hub's moments and songs come from these
        import inspect
        from . import feedback as FB
        h.update("".join(inspect.getsource(f_) for f_ in (FB.hub_calm, FB.hub_of, FB.calm_song, hub_starts)).encode())
    other = KEY_SKIP
    h.update(repr((k_songs, r, sorted((k, v) for k, v in os.environ.items() if k.startswith("CONDUCTOR_") and
                                      (k == "CONDUCTOR_EVENTS" or not k[10:].startswith(other))))).encode())
    st = lambda f: (os.path.basename(f), os.path.getsize(f), os.path.getmtime(f))
    h.update(repr([st(f) for f in [DENSE, os.path.join(HERE, "cache", "nn", "song_events.pkl")] +
                   sorted(glob.glob(os.path.join(HERE, "cache", "stems", "*_callouts.json"))) if os.path.exists(f)]).encode())
    if os.environ.get("CONDUCTOR_ROLLOUTS") and os.path.exists(rollout_cache()):   # the moments are the rollouts' then
        h.update(repr(st(rollout_cache())).encode())
    # the song files themselves, not what is loaded from them: those tables get filled in while a run goes on
    from .wave import WAV_DIR
    h.update(repr([st(GR.STRUCT), PROFILES and st(PROFILES), sorted(n for n in os.listdir(WAV_DIR) if n.endswith(".npy")),
                   [st(os.path.join(MEL_DIR, n)) for n in sorted(os.listdir(MEL_DIR)) if n.endswith(".json")]]).encode())
    return h.hexdigest()[:16]


def _moves(real, k_songs: int, r: int):
    """(every moment's candidate moves, their digest, whether they came from disk)."""
    import gc
    import hashlib
    f = os.path.join(RCACHE, f"moves_{_moves_key(k_songs, r)}.pkl")
    gc.disable()                                                      # millions of small objects: the collector only slows it
    try:
        # 2026-12-20: which moments too (CONDUCTOR_SKIP_HUB is out of the key but changes the moments; older files: the count)
        who = hashlib.sha1(repr([m.get("src") for m in real]).encode()).hexdigest()[:16]
        if os.path.exists(f):
            with open(f, "rb") as fh:
                head = pickle.load(fh)
                n, dig = head[:2]
                if n == len(real) and (len(head) < 3 or head[2] == who):
                    return pickle.load(fh), dig, True
        rng = random.Random((5 if r == 0 else 5 + 7919 * r) + 104729 * SONG_SEED)
        cands = [candidates_x(m, k_songs, rng) for m in real]
        h = hashlib.sha1()
        for cs in cands:
            _digest(h, [(c[1], c[2], c[3], c[5], c[6]) for c in cs])
        dig = h.hexdigest()
        try:
            os.makedirs(RCACHE, exist_ok=True)
            with open(f + ".tmp", "wb") as fh:
                pickle.dump((len(real), dig, who), fh, protocol=5)
                pickle.dump(cands, fh, protocol=5)
            os.replace(f + ".tmp", f)
            for old in sorted((os.path.join(RCACHE, n_) for n_ in os.listdir(RCACHE) if n_.startswith("moves_") and n_.endswith(".pkl")),
                              key=os.path.getmtime)[:-RCACHE_KEEP]:
                os.remove(old)
        except OSError as ex:                                         # a full disk must not cost the training
            print(f"move list not saved: {ex!r}", flush=True)
        return cands, dig, False
    finally:
        gc.enable()


# 2026-12-19 training fix (plan B2-B4): the move list as the net is offered it, in training and in the game. With the
# three switches of nn/state_in.py off this IS candidates' list, object for object.
from . import state_in as SI
from . import ahead as AH
from . import clash as CL
from . import more_blends as MB


def candidates_x(m, k_songs: int, rng, pool=None):
    """candidates(), then: jump points through the blend builder (CONDUCTOR_JUMP_BLEND); every move as it sounds from the
    state the music is in, and "stays" rows for what cannot start while a move runs (CONDUCTOR_STATE_IN); and, last in
    the list, "music back on the next bar" (CONDUCTOR_MUSIC_BACK)."""
    with CL.listing(m):
        return _candidates_x(m, k_songs, rng, pool)


def _candidates_x(m, k_songs: int, rng, pool=None):
    out = candidates(m, k_songs, rng, pool)
    if AH.LP.ON:                                  # 2026-12-21 pass 25 (CONDUCTOR_SHORT_LOOPS): 1-2 bars at the same intensity
        fine = frozenset()
        if AH.HD.ON:                              # 2026-12-21 (CONDUCTOR_HEARD): any length, if it sounds like where it is
            out, fine = AH.HD.clean(m, out)
        out = AH.shorten(m, out, fine)
        from . import gpu_routes as GR_
        if GR_.FILL_JOIN:                         # 2026-12-23: intense to intense inside the song: one bar of drums
            out = AH.fills(m, out)
        more_ = MB.extra(m, out) if MB.ON else []   # 2026-12-25 (CONDUCTOR_MORE_BLENDS): the same landings, more ways to join
        if SI.JUMP_BLEND:
            out = [c if SI.on_purpose(c[0]) else SI.jump_blend(m, c, rng) for c in out]   # ("(~": straight on purpose)
        out = out + (AH.moves(m) if AH.ON else []) + more_
        if SI.ON:
            out = SI.apply_state(m, out)
        return out + ([SI.back_move(m, out[0])] if SI.MUSIC_BACK else [])
    if AH.ON:                                     # 2026-12-20 pass 24 (CONDUCTOR_AHEAD_MOVES): leave before the song's next part
        out = out + AH.moves(m)
    if SI.JUMP_BLEND:
        out = [SI.jump_blend(m, c, rng) for c in out]
    if SI.ON:
        out = SI.apply_state(m, out)
    if SI.MUSIC_BACK:
        out = out + [SI.back_move(m, out[0])]
    return out


def widen_inputs(st: dict, mu, sd, F_old: int, FC: int, have: dict, want: dict):
    """A trained net's weights for a run with more input groups: the new columns get zero weights (mean 0, spread 1), so
    it starts out exactly as it was. have / want = {"end", "nst", "air"}: the widths of the mission-end, state and
    airlock inputs in the checkpoint / in this run. The groups lie in that order at the end of the inputs, so only a
    checkpoint that lacks the LAST ones can be widened; anything else stops the run.
    Returns (state dict, mu, sd, the groups added)."""
    import torch
    if F_old == FC:
        return st, mu, sd, []
    order = ("end", "nst", "air")
    miss = [g for g in order if not int(have.get(g) or 0) and int(want.get(g) or 0)]
    first = order.index(miss[0]) if miss else len(order)
    ok = bool(miss) and all(not int(have.get(g) or 0) for g in order[first:]) and \
        all(int(have.get(g) or 0) == int(want.get(g) or 0) for g in order[:first]) and \
        F_old == FC - sum(int(want[g]) for g in miss)
    if not ok:
        raise SystemExit(f"CONDUCTOR_INIT: {F_old} inputs, this run has {FC} (checkpoint groups {dict(have)}, this run {dict(want)}: "
                         f"only the last input groups can be new)")
    add = FC - F_old
    st = dict(st, **{"inp.0.weight": torch.nn.functional.pad(st["inp.0.weight"], (0, add))})
    mu = torch.cat([mu, torch.zeros(add, device=mu.device)])
    sd = torch.cat([sd, torch.ones(add, device=sd.device)])
    return st, mu, sd, miss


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
    if entry == "lead" and style not in ("mix", "dj", "djverb", "djblend") and not style.startswith(("gen1_", "gen2_")):
        layers.append({"name": "hook", "t0": tj, "t1": land})
    kind = {"punch": "cutmix", "cut": "cutmix", "game": "live"}.get(style, "learned_long" if entry == "lead" and
                                                                     style not in ("mix", "dj", "djverb", "djblend") else "dj")
    return {"kind": kind, "steps": [1], "layers": layers}


# ── teachers (training only) ─────────────────────────────────────────────────
# the join teacher of 2026-12-25 (nn/join_ear.py) in place of SeamNet; training only, off by default
JOIN_EAR = os.environ.get("CONDUCTOR_JOIN_EAR", "0") == "1"


def _seam_net():
    import torch
    if JOIN_EAR:                                                 # 2026-12-25: listens like MERT, fitted on the ratings, tested on songs left out
        from . import join_ear as JE
        if not JE.usable():
            raise SystemExit("CONDUCTOR_JOIN_EAR is on but that teacher is missing or missed its marks (cache/nn/join_ear.json)")
        return JE.load(), os.path.basename(JE.MODEL)
    from . import cohere as CH                                   # 2026-12-23 (CONDUCTOR_COHERE): 24 s, whole or not
    if CH.ON:
        if not CH.usable():
            raise SystemExit("CONDUCTOR_COHERE is on but the new join teacher is missing or failed its exam (cache/nn/cohere.json)")
        return CH.load(), os.path.basename(CH.MODEL)
    from . import seam as SN
    from .seam_ft import MODEL_FT
    net = SN.build().cuda()
    path = MODEL_FT if os.path.exists(MODEL_FT) else SN.MODEL
    ck = torch.load(path, map_location="cuda", weights_only=False)
    net.load_state_dict(ck["state"] if "state" in ck else ck)
    return net.eval(), os.path.basename(path)


def seam_scores(net, P, ct, n: int = 96, dur=None):
    """SeamNet logit of 'sounds natural' on the 5.9 s window around each change point. P (B,F,80) power; n at a time.
    dur: how long each join lasts (only the teacher of nn/join_ear.py asks; its ct is where the join begins)."""
    import torch
    if type(net).__name__ == "JoinEar":
        return net.score(P, ct, dur)
    if type(net).__name__ == "CohereNet":
        from . import cohere as CH
        return CH.score(net, P, ct)
    if len(ct) > n:
        return torch.cat([seam_scores(net, P[k:k + n], ct[k:k + n], n) for k in range(0, len(ct), n)])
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
    # training fix 2026-12-19 (CONDUCTOR_TGT_LEVEL_SILENT, off by default): with the melody down the teacher heard "drums +
    # bass" whatever their own gains, so a row with everything down read as the song's rhythm level, not as silence.
    silent = os.environ.get("CONDUCTOR_TGT_LEVEL_SILENT", "0") == "1"
    K2 = max([2] + [len((s.get("gains") or {}).get(st) or []) for c in cands for s in c for st in ("drums", "bass")]) if silent else 2
    res = []
    for c0 in range(0, len(cands), chunk):
        part = cands[c0:c0 + chunk]
        B = len(part)
        num = np.zeros((B, S, 8), np.float32)
        valid = np.zeros((B, S), bool)
        xs = np.broadcast_to(np.linspace(-1e5, 1e5, K, dtype=np.float32), (B, S, K)).copy()
        ys = np.ones((B, S, K), np.float32)
        if silent:
            xr = np.broadcast_to(np.linspace(-1e5, 1e5, K2, dtype=np.float32), (2, B, S, K2)).copy()
            yr = np.ones((2, B, S, K2), np.float32)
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
                if silent:
                    for ri, st in enumerate(("drums", "bass")):
                        pts = sorted((s.get("gains") or {}).get(st) or [])
                        if pts:
                            pts = pts + [pts[-1]] * (K2 - len(pts))
                            xr[ri, b, si] = np.array([q[0] for q in pts]) + np.arange(K2) * 1e-5
                            yr[ri, b, si] = [q[1] for q in pts]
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
        if silent:
            # Each second is heard as before, times how much of one whole song is audible in it: a song counts as loud as
            # the loudest of its melody, drums and bass. 0 where everything is out; exactly as before wherever one song
            # plays in full (so a blend, whose incoming song is still down, reads as it always did).
            gr = torch.maximum(G._interp(ts, torch.from_numpy(xr[0]).cuda(), torch.from_numpy(yr[0]).cuda()),
                               G._interp(ts, torch.from_numpy(xr[1]).cuda(), torch.from_numpy(yr[1]).cuda())).clamp(0, 1)
            aud = ((w * torch.maximum(gt, gr)).sum(1) / w.sum(1).clamp(max=1.0).clamp_min(1e-6)).clamp(0, 1)   # (B, 5)
            lv = lv * aud[:, None, :]
        res.append(((w * lv).sum((1, 2)) / w.sum((1, 2)).clamp_min(1e-6)).cpu())
    return torch.cat(res).numpy()


# ── the shipped model ────────────────────────────────────────────────────────
def conductor_net(F: int, d: int = 96, drop: float = 0.1, ne: int = NE, go_e: bool = False):
    """Candidate move (game timeline + action + rendered result (TMAX, F), song match (ne,)) -> score.
    go_e (training fix 2026-12-19, CONDUCTOR_TGT_GO; off = the net as it always was): the "move now?" output also reads
    the row's song inputs (song match, how near the song is to its length), through a second small head that starts at
    exactly zero. It is made last, so a net without it draws the same starting weights as before."""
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
            if go_e:
                self.move2 = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
                nn.init.zeros_(self.move2[2].weight)
                nn.init.zeros_(self.move2[2].bias)

        def forward(self, x, m, e, both=False, stems=False):
            h = self.inp(x)
            h = h + self.conv(h.transpose(1, 2)).transpose(1, 2) + self.pos
            h = self.tf(h, src_key_padding_mask=~m)
            w = self.att(h).squeeze(-1).masked_fill(~m, -1e4)
            z = (torch.softmax(w, 1)[..., None] * h).sum(1)
            if go_e:
                se = self.song(e)
                sc = self.out(torch.cat([z, se], -1)).squeeze(-1)
                if not (both or stems):
                    return sc
                mv = (self.move(z) + self.move2(torch.cat([z, se], -1))).squeeze(-1)
                return (sc, mv, torch.sigmoid(self.stems(z))) if stems else (sc, mv)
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
# 2026-12-16 closed loop: training moments from what the net ITSELF had playing (nn/rollout.py), not what the old director
# played in the recording. Off unless CONDUCTOR_ROLLOUTS=<folder of rollouts> is set; this sits outside the part of the
# file the move-list key is made from, so nothing changes for a run without it.
def rollout_moments(miss, every_s: float = 2.0):
    """dense_moments with the music of the rollouts in CONDUCTOR_ROLLOUTS: same decisions (same grid, same game strip),
    the timeline before each one is what the net had playing, and its history (song age, time since its last move and
    its last layer / hit, songs already played) is the true one. A share of the moments (CONDUCTOR_ROLLOUT_MIX, default
    half) keeps the recorded music so it doesn't forget; missions without a rollout (the unseen ones) are all recorded."""
    global DENSE
    if ROUNDS:
        from . import clash as CL_
        kept_ = []
        with CL_.picking(kept_):
            kept_.extend(_round_moments(miss, every_s))
        return kept_
    import zlib
    from ..moments import PRE_S, POST_S, STEP
    from . import tiers as TI, rollout as RO
    d = os.path.abspath(os.environ["CONDUCTOR_ROLLOUTS"])
    mix =float(os.environ.get("CONDUCTOR_ROLLOUT_MIX", "0.5"))
    files = RO.files(d)
    if not files:
        raise FileNotFoundError(f"CONDUCTOR_ROLLOUTS: no rollouts in {d}")
    sig = ("rollouts", RO.VERSION, every_s, [(n, len(r)) for n, r in miss], TI.VERSION if TI.ON else None, d, mix,
           [(os.path.basename(f), os.path.getsize(f), os.path.getmtime(f)) for _, f in sorted(files.items())])
    cache = rollout_cache()
    if os.path.exists(cache):
        s_, out = pickle.load(open(cache, "rb"))
        if s_ == sig:
            return out
    base = dense_moments(miss, every_s)                       # the recorded music (its own cache, as ever)
    a, b = int(PRE_S / STEP), int(POST_S / STEP)
    meta = _meta()
    good = lambda q: not (q["key"] is None or q["pos"] is None or q["key"] not in meta)
    scratch = os.path.join(d, "_dense_scratch.pkl")
    out, nb, kth, n_ro = [], 0, {}, 0
    for name, rows in miss:
        k = kth.get(name, 0)
        kth[name] = k + 1
        idx = list(range(a + 1, len(rows) - b - 1, max(1, int(round(every_s / STEP)))))      # dense_moments' decisions
        if TI.ON:
            ts = np.array([q["t"] for q in rows], np.float64)
            extra = {int(np.searchsorted(ts, x + 0.6)) for x, _, _ in TI.timeline(name)}
            idx = sorted(set(idx) | {i for i in extra if a + 1 <= i < len(rows) - b - 1})
        rec_i = [i for i in idx if good(rows[i])]
        rec = base[nb:nb + len(rec_i)]
        nb += len(rec_i)
        if len(rec) != len(rec_i) or any(m["src"] != f"{name}@{rows[i]['t']:.0f}" for i, m in zip(rec_i, rec)):
            raise RuntimeError(f"rollout_moments: {name} mission {k} does not line up with dense_moments")
        if (name, k) not in files:
            out += [dict(m) for m in rec]
            continue
        ro = pickle.load(open(files[(name, k)], "rb"))
        if ro.get("generated"):
            raise RuntimeError(f"{files[(name, k)]} is a GENERATED extra replay; use CONDUCTOR_GENERATED, so its label is kept")
        al = RO.aligned(ro, rows, meta)
        rows2 = [dict(q, key=al["key"][j], pos=al["pos"][j], dir=al["dir"][j]) if al["ok"][j] else dict(q, key=None, pos=None)
                 for j, q in enumerate(rows)]
        keep, DENSE = DENSE, scratch                          # dense_moments itself, on these rows, without its cache
        try:
            if os.path.exists(scratch):
                os.remove(scratch)
            mine = dense_moments([(name, rows2)], every_s)
        finally:
            DENSE = keep
            if os.path.exists(scratch):
                os.remove(scratch)
        ro_i = [i for i in idx if good(rows2[i])]
        if len(mine) != len(ro_i):
            raise RuntimeError(f"rollout_moments: {name} mission {k}: {len(mine)} moments for {len(ro_i)} decisions")
        bad = np.concatenate([[0], np.cumsum(~al["ok"])])     # the 10 s before the decision must all be the rollout's
        by_rec = dict(zip(rec_i, rec))
        by_ro = {i: m for i, m in zip(ro_i, mine) if bad[i + 1] == bad[i - a]}
        for i in idx:
            mr, mn = by_rec.get(i), by_ro.get(i)
            if mn is not None and (mr is None or zlib.crc32(f"{name}|{k}|{i}".encode()) % 10000 >= mix * 10000):
                out.append(RO.history(mn, ro, al, i))
                n_ro += 1
            elif mr is not None:
                out.append(dict(mr))
    if nb != len(base):
        raise RuntimeError("rollout_moments: the missions do not line up with dense_moments")
    for i, m in enumerate(out):
        m["rid"] = i
    print(f"rollouts: {n_ro} of {len(out)} moments from what the net itself played ({len(files)} missions in {d})", flush=True)
    with open(cache + ".tmp", "wb") as fh:
        pickle.dump((sig, out), fh)
    os.replace(cache + ".tmp", cache)
    return out


def rollout_cache() -> str:
    if ROUND_DIR:                                             # a round's own cache: never the shared one
        return os.path.join(ROUND_DIR, "moments_rollout.pkl")
    return DENSE.replace(".pkl", "_rollout.pkl")


# ── self-training rounds (nn/rounds.py, 2026-12-19, plan phase D). Off unless CONDUCTOR_ROUNDS=1 (the driver sets it) ─
# One round: the parent net plays the training missions (rollout.py --strict), the decisions it met become the moments
# (with the state it had BEFORE deciding), older rounds' moments join thinned to the budget, half of each batch comes
# from the newest round, the reports and the night-best net go to the round's folder, holdout.json is never written.
ROUNDS = os.environ.get("CONDUCTOR_ROUNDS", "0") == "1"
ROUND_DIR = os.path.abspath(os.environ["CONDUCTOR_ROUND_DIR"]) if ROUNDS and os.environ.get("CONDUCTOR_ROUND_DIR") else ""
ROUND_K = int(os.environ.get("CONDUCTOR_ROUND", "1") or 1) if ROUNDS else 0
ROUND_BUDGET = int(os.environ.get("CONDUCTOR_BUDGET", "27000") or 27000)                                          # real moments in all (pass 20's proven RAM / VRAM footprint)
ROUND_INFO: dict = {}
if ROUND_DIR:
    REPORT = os.path.join(ROUND_DIR, "report.json")


def _night_best(sfx: str) -> str:
    return os.path.join(ROUND_DIR, "night_best.pt") if ROUND_DIR else MODEL.replace(".pt", sfx + "_night_best.pt")


def _hold_recordings() -> set:
    hf = os.path.join(HERE, "cache", "nn", "holdout.json")
    return set(json.load(open(hf))["hold"]) if os.path.exists(hf) else set()


def _snap_rows(dec2, ts, bad, a: int, b: int, good) -> tuple:
    """The rows the net's decisions sit on: {row: snapshot}, plus why the others were dropped. A decision maps to its
    nearest row (<= 0.11 s), the 10 s before it must be the rollout's own, two on one row keep the first."""
    snaps, drop = {}, {}
    for s in dec2:
        if not s.get("ok"):
            why = "no moment (no song / not in charge)"
        else:
            j = int(np.clip(np.searchsorted(ts, s["t"]), 1, len(ts) - 1))
            i = j - 1 if abs(ts[j - 1] - s["t"]) <= abs(ts[j] - s["t"]) else j
            why = ("off the rows" if abs(ts[i] - s["t"]) > 0.11 else "mission edge" if not (a + 1 <= i < len(ts) - b - 1)
                   else "10 s before not covered" if bad[i + 1] != bad[i - a] else "two on one row" if i in snaps
                   else "no song on the row" if not good(i) else None)
            if why is None:
                snaps[i] = s
                continue
        drop[why] = drop.get(why, 0) + 1
    return snaps, drop


def half_weights(w, old):
    """Sampling weights (per training moment) rescaled so the newest round and the older ones each draw half of every
    batch; the weights inside each group (stake, marked stretches) keep their ratios. w, old: tensors on one device."""
    import torch
    w = w.float()
    return torch.where(old, 0.5 * w / w[old].sum(), 0.5 * w / w[~old].sum()) * len(w)


def thin_older(older: dict, room: int, pass_tag: str) -> list:
    """Older rounds' moments {k: [moments]} thinned to `room` in all, an equal share per round, deterministic."""
    out = []
    ks = sorted(older, key=lambda k: (len(older[k]), str(k)))      # smallest first: what a small round leaves goes to the rest
    for n_, k in enumerate(ks):
        share = max(0, (room - len(out)) // (len(ks) - n_))
        ms = list(older[k])
        if len(ms) > share:
            ms = random.Random(f"{pass_tag}|{ROUND_K}|{k}").sample(ms, share)
            ms.sort(key=lambda m: m.get("tg", 0.0))
        out += ms
    return out


def older_passes(paths, miss, hold: set) -> tuple:
    """2026-12-22 (CONDUCTOR_OLD_MOMENTS = moments.pkl files of earlier passes, split by os.pathsep; training only, off by
    default): the decisions earlier nets took, as older rounds: {name: [moments]}. Mostly the same missions with other music
    playing, so they add situations, not games. Only missions in today's training list, never a held-out recording; the game's
    moments are read again by today's rules (a horde, a special that stands out, were defined otherwise then)."""
    from . import tiers as TI
    span, out, inf, tls = {}, {}, {}, {}
    for name, rows in miss:
        if rows and name not in hold:
            span.setdefault(name, []).append((float(rows[0]["t"]), float(rows[-1]["t"])))
    for p in paths:
        p = os.path.abspath(p)
        nm, keep, c = "/".join(os.path.normpath(p).split(os.sep)[-3:-1]), [], {"had": 0, "not a training mission": 0, "extra replay": 0}
        for m in pickle.load(open(p, "rb")):
            c["had"] += 1
            rec, tg = m["src"].split("@")[0], m.get("tg")
            if tg is None or not any(a - 1.0 <= float(tg) <= b + 1.0 for a, b in span.get(rec, ())):
                c["not a training mission"] += 1
                continue
            if m.get("generated"):
                c["extra replay"] += 1
                continue
            if TI.ON:
                if rec not in tls:
                    tls[rec] = TI.timeline(rec)
                m["mo"] = TI.recent(tls[rec], float(tg))
            m["round"], m["from pass"] = 0, nm
            keep.append(m)
        if not keep:
            raise RuntimeError(f"CONDUCTOR_OLD_MOMENTS: nothing usable in {p} ({c})")
        out[nm], inf[nm] = keep, dict(c, kept=len(keep))
        print(f"rounds: older pass {nm}: {inf[nm]}", flush=True)
    return out, inf


def hub_starts(moms: list, n: int, seed: int) -> list:
    """2026-12-21 pass 25 (CONDUCTOR_HUB_STARTS = share of the decisions): n hub decisions with a calm song playing at a chosen
    place - its game is a real calm hub decision's, only the music is put there (one song, playing alone for the whole strip,
    its last move long over). Half stand in a build part (or any part that isn't explore / bridge), a quarter in a calm part
    within the loop window of one, a quarter anywhere. The recording's name stays, so no held-out mission leaks."""
    from . import feedback as FB, gpu_routes as GR, loops as LP
    src = [m for m in moms if FB.hub_calm(m)]
    meta, songs = _meta(), []
    for k, st in sorted(GR.struct().items()):
        if k in meta and meta[k]["len"] > 60.0 and FB.calm_song(k) and GR.parts(k, False):
            off = [(max(12.0, a), b) for a, b, role, _ in st["sec"] if role != "skip" and role not in LP.CALM_ROLES and b > max(12.0, a) + 1.0]
            songs.append((k, st, off))
    mixed = [x for x in songs if x[2]]
    if not src or not songs or n <= 0:
        return []
    rs, out = random.Random(f"hub starts|{seed}"), []
    for i in range(n):
        m = rs.choice(src)
        k, st, off = rs.choice(mixed if mixed and i % 4 != 3 else songs)
        end = float(meta[k]["len"]) - 12.0
        p = rs.uniform(12.0, end)
        if off and i % 4 != 3:
            a, b = rs.choice(off)
            p = rs.uniform(a, b) if i % 4 < 2 else a - rs.uniform(0.6, LP.window(LP.bar_of(st)))
        p = min(max(12.0, p), end)
        age = rs.uniform(12.0, max(13.0, min(p, 150.0)))
        out.append(dict(m, key=k, pre=[], cur={"key": k, "t0": 0.0, "at": p - DEC}, pdec=p, song_s=age, changes=0, since_move=age,
                        since_accent=1e9, stretch_s=0.0, plays={k: 1}, blend_left=0.0, pending=False, busy=False, busy_left=0.0, lanes=None, runs=[],
                        acc=[], levels=(1.0, 1.0, 1.0), hub_start=True))
        out[-1].pop("ahead_kept_x", None)
    return out


def _generated_moments(miss, every_s: float, hold: set) -> tuple:
    """2026-12-22 (CONDUCTOR_GENERATED = folders of extra replays, split by os.pathsep; training only, off by default): the
    decisions of the extra replays (nn/more_replays.py) around a major / medium moment or within PILE_S s of the net's own last
    move or hit. Each carries m["generated"] = the replay's label, so they can always be told from a round's own replays and
    weighed or dropped. A file without the label is refused; held-out recordings never enter."""
    from ..moments import PRE_S, POST_S, STEP
    from . import feedback as FB, rollout as RO, tiers as TI
    dirs = [os.path.abspath(p) for p in os.environ.get("CONDUCTOR_GENERATED", "").split(os.pathsep) if p.strip()]
    out, inf = [], {}
    a, b, meta = int(PRE_S / STEP), int(POST_S / STEP), _meta()
    for d in dirs:
        ix, c = RO.index(d), {"missions": 0, "missions without a replay": 0, "decisions": 0, "state differs": 0, "kept": 0}
        if not ix:
            raise RuntimeError(f"CONDUCTOR_GENERATED: no replays in {d}")
        for name, rows in miss:
            if name in hold or not rows:
                continue
            p = RO.find(ix, name, float(rows[0]["t"]), 1.0)
            if p is None:
                c["missions without a replay"] += 1
                continue
            ro = pickle.load(open(p, "rb"))
            if not ro.get("generated"):
                raise RuntimeError(f"CONDUCTOR_GENERATED: {p} is not labelled generated")
            al = RO.aligned(ro, rows, meta)
            rows2 = [dict(q, key=al["key"][j], pos=al["pos"][j], dir=al["dir"][j]) if al["ok"][j] else dict(q, key=None, pos=None)
                     for j, q in enumerate(rows)]
            good = lambda i: not (rows2[i]["key"] is None or rows2[i]["pos"] is None or rows2[i]["key"] not in meta)
            snaps, _ = _snap_rows(ro["dec2"], al["t"], np.concatenate([[0], np.cumsum(~al["ok"])]), a, b, good)
            idx = sorted(snaps)
            mine = dense_moments([(name, rows2)], every_s, at={name: idx})
            if len(mine) != len(idx):
                raise RuntimeError(f"generated: {name}@{rows[0]['t']:.0f}: {len(mine)} moments for {len(idx)} decisions")
            c["missions"] += 1
            for i, m in zip(idx, mine):
                s = snaps[i]
                m = RO.state(m, ro, al, i, s)
                c["decisions"] += 1
                lv = s.get("live") or {}
                if lv.get("key") is not None and (al["km"].get(lv["key"], lv["key"]) != m["key"]
                                                  or abs(float(lv["pdec"]) - float(m["pdec"])) > 0.3):
                    c["state differs"] += 1
                    continue
                mo = TI.now_moment(m.get("mo"))
                if (mo is not None and mo[2] in ("major", "medium")) or min(m["since_move"], m["since_accent"]) < FB.PILE_S:
                    m["round"], m["generated"] = ROUND_K, str(ro["generated"])
                    out.append(m)
                    c["kept"] += 1
        if c["state differs"] > 0.03 * max(1, c["decisions"]):
            raise RuntimeError(f"generated: training does not rebuild what the net heard ({d}: {c})")
        inf[os.path.basename(d)] = c
        print(f"rounds: GENERATED replays {os.path.basename(d)}: {c}", flush=True)
    return out, inf


def _round_moments(miss, every_s: float = 2.0):
    """Round mode: the moments are the decisions the parent net took in its rollouts (found by mission START TIME, not by
    number: training drops the hub stretches and numbers on), each with the state it met before deciding; held-out
    recordings keep their recorded moments (they are only ever validation); then the older rounds' moments, thinned."""
    from ..moments import PRE_S, POST_S, STEP
    from . import rollout as RO, tiers as TI
    d = os.path.abspath(os.environ["CONDUCTOR_ROLLOUTS"])
    ix = RO.index(d)
    hold = _hold_recordings()
    sig = ("rounds", 1, RO.VERSION, every_s, [(n, len(r)) for n, r in miss], TI.VERSION if TI.ON else None, sorted(hold),
           [(os.path.basename(p), os.path.getsize(p), os.path.getmtime(p)) for v in ix.values() for _, _, p in v])
    cache, new = rollout_cache(), None
    if os.path.exists(cache):
        s_, new_ = pickle.load(open(cache, "rb"))
        if s_ == sig:
            new = new_
    base = dense_moments(miss, every_s)                       # recorded music: only the held-out recordings keep it
    held = [dict(m) for m in base if m["src"].split("@")[0] in hold]
    a, b = int(PRE_S / STEP), int(POST_S / STEP)
    meta = _meta()
    info = {"round": ROUND_K, "rollouts": d, "dropped decisions": {}, "missions": 0}
    if new is None:
        new, missing, kmatch, pd_ = [], [], [], []
        for name, rows in miss:
            if name in hold or not rows:
                continue
            p = RO.find(ix, name, float(rows[0]["t"]), 1.0)
            if p is None:
                missing.append(f"{name}@{rows[0]['t']:.0f}")
                continue
            ro = pickle.load(open(p, "rb"))
            if ro.get("generated"):
                raise RuntimeError(f"rounds: {p} is a GENERATED extra replay; use CONDUCTOR_GENERATED, so its label is kept")
            if "dec2" not in ro:
                raise RuntimeError(f"rounds: {p} has no decision snapshots (made without --strict / --out)")
            al = RO.aligned(ro, rows, meta)
            rows2 = [dict(q, key=al["key"][j], pos=al["pos"][j], dir=al["dir"][j]) if al["ok"][j] else dict(q, key=None, pos=None)
                     for j, q in enumerate(rows)]
            good = lambda i: not (rows2[i]["key"] is None or rows2[i]["pos"] is None or rows2[i]["key"] not in meta)
            bad = np.concatenate([[0], np.cumsum(~al["ok"])])
            snaps, drop = _snap_rows(ro["dec2"], al["t"], bad, a, b, good)
            for k_, v_ in drop.items():
                info["dropped decisions"][k_] = info["dropped decisions"].get(k_, 0) + v_
            idx = sorted(snaps)
            mine = dense_moments([(name, rows2)], every_s, at={name: idx})
            if len(mine) != len(idx):
                raise RuntimeError(f"rounds: {name}@{rows[0]['t']:.0f}: {len(mine)} moments for {len(idx)} decisions")
            for i, m in zip(idx, mine):
                s = snaps[i]
                m = RO.state(m, ro, al, i, s)
                m["round"] = ROUND_K
                lv = s.get("live") or {}
                if lv.get("key") is not None:
                    same_, d_ = al["km"].get(lv["key"], lv["key"]) == m["key"], abs(float(lv["pdec"]) - float(m["pdec"]))
                    kmatch.append(same_)
                    pd_.append(d_)
                    # 2026-12-20: a decision whose rebuilt state differs from what the net met (pass 22 r1: 261 of
                    # 17,943, mostly mid-blend / alias keys) is dropped, not trained on wrong; the share is checked below
                    if not same_ or d_ > 0.3:
                        info["dropped decisions"]["state differs"] = info["dropped decisions"].get("state differs", 0) + 1
                        continue
                new.append(m)
            info["missions"] += 1
        if missing:
            raise RuntimeError(f"rounds: no rollout for {len(missing)} training mission(s): {missing[:5]}")
        info["state match: same song"] = round(float(np.mean(kmatch)), 4) if kmatch else None
        info["state match: p99 |song position at the decision| difference s"] = round(float(np.percentile(pd_, 99)), 3) if pd_ else None
        if kmatch:
            pk_ = np.asarray(kmatch, bool) & (np.asarray(pd_) <= 0.3)
            info["state match: share kept"] = round(float(pk_.mean()), 4)
            print(f"rounds: {int((~pk_).sum())} of {len(pk_)} decisions dropped (rebuilt state differs)", flush=True)
        if kmatch and (np.mean(kmatch) < 0.98 or (1.0 - info["state match: share kept"]) > 0.03):
            raise RuntimeError(f"rounds: training does not rebuild what the net heard ({info})")
        with open(cache + ".tmp", "wb") as fh:
            pickle.dump((sig, new), fh)
        os.replace(cache + ".tmp", cache)
        with open(os.path.join(ROUND_DIR, "moments.pkl") + ".tmp", "wb") as fh:   # what later rounds load
            pickle.dump(new, fh, protocol=4)
        os.replace(os.path.join(ROUND_DIR, "moments.pkl") + ".tmp", os.path.join(ROUND_DIR, "moments.pkl"))
    older = {}
    pdir = os.path.dirname(ROUND_DIR)
    for k in range(1, ROUND_K):
        p = os.path.join(pdir, f"r{k}", "moments.pkl")
        if os.path.exists(p):
            older[k] = [m for m in pickle.load(open(p, "rb")) if m["src"].split("@")[0] not in hold]
    old_files = [x.strip() for x in os.environ.get("CONDUCTOR_OLD_MOMENTS", "").split(os.pathsep) if x.strip()]
    if old_files:
        more_, info["decisions of earlier passes"] = older_passes(old_files, miss, hold)
        older.update(more_)
    # 2026-12-20 pass 24: the hub is kept to a share of the net's own decisions (CONDUCTOR_HUB_TRAIN, CONDUCTOR_HUB_SHARE), and
    # when the budget thins, decisions where the song is about to run into (or ran into) a part that doesn't fit are kept
    # CONDUCTOR_AHEAD_WEIGHT times as readily (the total stays the budget). Both off: exactly as before.
    from . import feedback as FB_
    w_ah = float(os.environ.get("CONDUCTOR_AHEAD_WEIGHT", "1") or 1)
    pref = None
    if FB_.P24 and (w_ah > 1.0 or FB_.HUB) and new:
        FB_.set_future(miss)
        FB_.set_hub(miss)
        from . import known as KN_
        def pref_(kv_):
            fl_ = [FB_.ahead_flags(m) for m in kv_]
            if not FB_.LOOP:
                return fl_, np.array([f_[0] <= FB_.HOT_S or f_[2] > 0.5 for f_ in fl_], bool)
            # pass 25: a loop is needed now (the couple of bars, not 24 s) + the same look with nothing wrong: kept alike
            return fl_, np.array([FB_.loop_wanted(FB_.loop_flags(m, f_), f_) or FB_.loop_fits_near(dict(m, hub=f_[4] > 0.5))
                                  for m, f_ in zip(kv_, fl_)], bool)
        if KN_.ON:                                            # which decisions are kept is teaching too: by the likely futures
            import torch
            from . import foresee as FS_
            kv_ = KN_.views(new, FS_.for_moments(torch.load(FS_.OUT, map_location="cpu", weights_only=False), miss, new, every_s,
                                                 t_of=lambda m: m.get("tg")), hold)
            got_ = [pref_([KN_.draw(m, k_) for m in kv_]) for k_ in range(KN_.DRAWS)]
            fl_, pref = got_[0][0], np.mean([x[1] for x in got_], 0) >= 0.5
        else:
            fl_, pref = pref_(new)
        hub_ = np.array([f_[4] > 0.5 for f_ in fl_], bool)
        info["pass 24: net's own decisions ahead / ran-into, in the hub"] = [int(pref.sum()), int(hub_.sum()), len(new)]
        cap_ = float(os.environ.get("CONDUCTOR_HUB_SHARE", "0.15") or 0.15)
        if FB_.HUB and hub_.sum() > cap_ * len(new):
            n_keep = int(cap_ * (len(new) - hub_.sum()) / max(1e-6, 1.0 - cap_))
            ih_ = np.flatnonzero(hub_)
            drop_ = set(random.Random(ROUND_K * 7919 + 3).sample(list(ih_), max(0, len(ih_) - n_keep)))
            new = [m for i_, m in enumerate(new) if i_ not in drop_]
            pref = np.array([x for i_, x in enumerate(pref) if i_ not in drop_], bool)
            info["pass 24: hub decisions kept to the share (kept / had)"] = [int(len(ih_) - len(drop_)), int(len(ih_)), cap_]
    hs_ = float(os.environ.get("CONDUCTOR_HUB_STARTS", "0") or 0)
    if hs_ > 0.0 and FB_.LOOP and new:                        # 2026-12-21 pass 25: calm songs at any position in the hub (builds
        FB_.set_future(miss)                                  # too): no replay ever had a calm song in its build part there
        FB_.set_hub(miss)
        mine_, theirs_ = hub_starts(new, int(hs_ * len(new)), ROUND_K), hub_starts(held, int(hs_ * len(held)), 0)
        new, held = new + mine_, held + theirs_
        if pref is not None:
            pref = np.concatenate([pref, np.ones(len(mine_), bool)])
        info["pass 25: hub decisions with a calm song put at any position (net's own, held-out)"] = [len(mine_), len(theirs_)]
        if not mine_:
            raise RuntimeError("CONDUCTOR_HUB_STARTS: no hub decision (or no calm song) to make them from")
    if os.environ.get("CONDUCTOR_GENERATED"):                 # 2026-12-22: extra replays, at most this share of the net's own
        gen, info["GENERATED extra replays (not from the round's own replays)"] = _generated_moments(miss, every_s, hold)
        if FB_.HUB and gen:                                   # the hub's share limit counts for them too
            FB_.set_future(miss)
            FB_.set_hub(miss)
            h_ = [m for m in gen if FB_.ahead_flags(m)[4] > 0.5]
            ids_, cap_ = {id(m) for m in h_}, float(os.environ.get("CONDUCTOR_HUB_SHARE", "0.15") or 0.15)
            n_h = min(len(h_), int(cap_ * (len(gen) - len(h_)) / max(1e-6, 1.0 - cap_)))
            keep_h = {id(m) for m in random.Random(ROUND_K * 7919 + 7).sample(h_, n_h)}
            gen = [m for m in gen if id(m) not in ids_ or id(m) in keep_h]
            info["GENERATED hub decisions kept to the share (kept / had)"] = [n_h, len(h_)]
        gs_ = min(0.9, max(0.0, float(os.environ.get("CONDUCTOR_GENERATED_SHARE", "0.4") or 0.4)))
        n_gen = min(len(gen), int(len(new) * gs_ / (1.0 - gs_)))
        gen = random.Random(ROUND_K * 7919 + 5).sample(gen, n_gen)
        new = new + gen
        if pref is not None:
            pref = np.concatenate([pref, np.zeros(len(gen), bool)])
    hb_ = int(os.environ.get("CONDUCTOR_BUDGET_HELD", "0") or 0)   # 2026-12-22: the held-out decisions on a budget of their own (they
    n_held = len(held)                                        # are only ever a check); 0 = they share the round's, as before
    if hb_:
        if n_held > hb_:
            held = random.Random(ROUND_K * 7919 + 9).sample(held, hb_)
        info["held-out recorded, on their own budget (kept / had)"] = [len(held), n_held]
        outside, held = held, []
    room = max(0, ROUND_BUDGET - len(new) - len(held))
    if len(new) + len(held) > ROUND_BUDGET:                   # 2026-12-20: pass 23 r1 had 18.8k + 12.1k and ran out of system RAM;
        keep_ = ROUND_BUDGET / (len(new) + len(held))         # hold the budget by thinning both alike (seeded, the same every run)
        rs_k = random.Random(ROUND_K * 7919 + 1)
        n0_, h0_ = len(new), len(held)
        if pref is not None and w_ah > 1.0:
            nf_, no_ = int(pref.sum()), int((~pref).sum())
            k_o = keep_ * len(new) / max(1e-9, no_ + nf_ * w_ah)
            k_f = min(1.0, k_o * w_ah)
            if k_f >= 1.0:
                k_o = max(0.0, (keep_ * len(new) - nf_) / max(1, no_))
            rx_ = min(w_ah, k_f / k_o) if k_o > 1e-9 else w_ah   # how much more readily they were kept: the stake draws
            new_ = []                                             # them only W / rx_ more often, so W in all (2026-12-20 review)
            for m, f_ in zip(new, pref):
                if rs_k.random() < (k_f if f_ else k_o):
                    new_.append(dict(m, ahead_kept_x=rx_) if f_ else m)
            new = new_
            info["pass 24: kept when thinning (ahead / ran-into, the rest; x)"] = [round(k_f, 3), round(k_o, 3), round(rx_, 3)]
        else:
            new = [m for m in new if rs_k.random() < keep_]
        held = [m for m in held if rs_k.random() < keep_]
        info["thinned to the round budget (net's own, held-out recorded: kept / had)"] = [[len(new), n0_], [len(held), h0_]]
        print(f"rounds: thinned to the {ROUND_BUDGET} budget: net's own {len(new)}/{n0_}, held-out recorded {len(held)}/{h0_}", flush=True)
    if hb_:
        held = outside
    old = thin_older(older, room, os.path.basename(pdir))
    out = [dict(m) for m in new] + [dict(m) for m in old] + held
    for i, m in enumerate(out):
        m["rid"] = i
    n_gen = sum(1 for m in new if m.get("generated"))
    if n_gen:
        info["GENERATED decisions in training (of the net's own)"] = [n_gen, len(new)]
        print(f"rounds: {n_gen} of the net's own {len(new)} decisions are GENERATED (extra replays)", flush=True)
    info.update({"newest round moments": len(new), "older rounds' moments (kept / had)": [len(old), sum(map(len, older.values()))],
                 "held-out recorded moments": len(held)})
    ROUND_INFO.update(info)
    print(f"rounds: round {ROUND_K}: {len(new)} decisions of the net's own, {len(old)} from older rounds, "
          f"{len(held)} recorded on held-out recordings", flush=True)
    return out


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
        rounds=1, polite=None, headroom=None, duty=1.0, w_run=None, w_loop=None, w_due=None, teacher_only=False) -> dict:
    import torch
    from .dash import Dash
    from .gpu import release, free_mb
    from . import judge2 as J2                                # C5: judge description remap + reliability blend (flags, default off)
    # 2026-12-10 night pass 2: target weights overridable from the environment (no CLI churn)
    w_run = float(os.environ.get("CONDUCTOR_W_RUN", "0") or 0) if w_run is None else w_run
    w_level = float(os.environ.get("CONDUCTOR_W_LEVEL", w_level))
    w_seam = float(os.environ.get("CONDUCTOR_W_SEAM", w_seam))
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
        headroom = int(os.environ.get("CONDUCTOR_HEADROOM") or (6000 if polite else 4000))
    rep = {"recordings": n_rec, "songs per moment": k_songs, "decision every s": every_s, "joins": list(JOINS)}
    # training fix 2026-12-19, package C (nn/teacher_target.py): the two-part target, the checked teacher, honest numbers.
    # Every switch is off unless set to 1; with all of them off this run is the run it always was. teacher_only: the
    # teachers sit their exam and nothing is trained (the `teacher` command).
    from . import teacher_target as TG
    tsw = TG.Switches()
    if tsw.any() or teacher_only:
        bad_ = TG.flag_problems(steps=None if teacher_only else steps, teacher_only=teacher_only)
        for b_ in bad_:
            print("TEACHER FLAGS: " + b_, flush=True)
        if bad_:
            raise SystemExit(TG.EXIT_FLAGS)
        rep["training fix 2026-12-19: teacher switches"] = {k_: v_ for k_, v_ in vars(tsw).items() if v_ is not False and (v_ is not None)}
    if os.environ.get("CONDUCTOR_HUB_TRAIN", "0") == "1" and os.environ.get("CONDUCTOR_SKIP_HUB", "0") == "1":
        raise SystemExit("CONDUCTOR_HUB_TRAIN=1 trains on the hub: set CONDUCTOR_SKIP_HUB=0")
    if ROUNDS:                                                # a round writes only into its own folder (nn/rounds.py)
        out_ =os.path.abspath(os.environ.get("CONDUCTOR_OUT_MODEL") or MODEL)
        if (rounds != 1 or not ROUND_DIR or not os.environ.get("CONDUCTOR_ROLLOUTS") or n_rec is not None
                or os.path.dirname(out_) != ROUND_DIR or os.environ.get("CONDUCTOR_RCACHE_ADOPT")):
            raise SystemExit("CONDUCTOR_ROUNDS=1: run all ... rounds=1, with CONDUCTOR_ROUND_DIR, CONDUCTOR_ROLLOUTS and "
                             "CONDUCTOR_OUT_MODEL inside the round's folder (set by nn/rounds.py)")
    D = torch.load(DATA, weights_only=False)
    y = D["y"].numpy()
    Fdim = D["x"].shape[-1]
    # 2026-12-11: the song event map as extra net inputs (conductor net only; the judge hears as before)
    from . import event_feats as EF
    NEV = EF.NEV if os.environ.get("CONDUCTOR_EV", "0") == "1" else 0
    # 2026-12-13: what it foresees (foresee.py: hordes, crowds, bosses, specials in the next seconds) as inputs, every tick
    from . import foresee as FS
    fore_ck = torch.load(FS.OUT, map_location="cpu", weights_only=False) if os.environ.get("CONDUCTOR_FORESEE", "0") == "1" else None
    NFC = int(fore_ck.get("nout") or FS.NOUT) if fore_ck else 0
    # 2026-12-18 user (mission end): + in the victory cutscene / on the results screen / time since victory, every tick
    # (nn/mission_end.py), after everything else; CONDUCTOR_MISSION_END=1 only
    from . import mission_end as ME
    NEND = ME.NF if ME.ON else 0
    # 2026-12-19 training fix: + what it has playing and already did (nn/state_in.py, CONDUCTOR_STATE_IN=1) and the
    # airlock / start-zone telemetry (nn/airlock.py, CONDUCTOR_AIRLOCK=1), in that order, after everything else
    from . import airlock as AL
    if SI.BAD:                                                # a run never goes on without a switch it was asked for
        raise SystemExit("CONDUCTOR_MUSIC_BACK=1 needs CONDUCTOR_STATE_IN=1 (nn/state_in.py): set both, or neither")
    NS, NAIR = SI.NF, (AL.NF if AL.on() else 0)
    O_FC, O_END, O_ST = Fdim + NEV, Fdim + NEV + NFC, Fdim + NEV + NFC + NEND       # where each group starts
    O_AIR = O_ST + NS
    FC = Fdim + NEV + NFC + NEND + NS + NAIR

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
    real = rollout_moments(miss, every_s) if os.environ.get("CONDUCTOR_ROLLOUTS") else dense_moments(miss, every_s)
    if os.environ.get("CONDUCTOR_ROLLOUTS"):
        rep["moments from the net's own rollouts"] = int(sum(bool(m.get("ro")) for m in real))
    if ROUNDS:
        rep["self-training round"] = dict(ROUND_INFO)
    rs_s = random.Random(29)                                  # (CONDUCTOR_STATE_IN: its own draws, the old ones stay as they were)
    if os.environ.get("CONDUCTOR_FREE", "0") == "1":          # the old director overplayed its songs: half of all moments were
        rs_ = random.Random(23)                               # "overdue" and staying was hardly ever right. Song ages as they are
        real = [dict(m) for m in real]                        # live: anything from just started to a little past its length
        for m in real:
            if m.get("ro"):                                   # from a rollout: its true history is already on it
                continue
            ln_ = (_meta().get(m["key"]) or {}).get("len")
            if ln_ and rs_.random() < 0.8:
                m["song_s"] = rs_.uniform(5.0, ln_ + 60.0)         # 2026-12-14: + 60 (was 25), too few overdue ones to learn from
            if ln_ and rs_.random() < 0.2:                       # 2026-12-14: pass 14 left 14 songs within 20 s, a moment it had
                m["song_s"] = rs_.uniform(4.0, 45.0)             # hardly ever been shown
            m["since_move"] = rs_.uniform(0.5, 8.0) if rs_.random() < 0.3 else rs_.uniform(8.0, 45.0)   # its last move, stems too
            m["since_move"] = min(m["since_move"], max(0.5, m.get("song_s", 1e9)))
            m["since_accent"] = rs_.uniform(0.5, 15.0) if rs_.random() < 0.35 else rs_.uniform(15.0, 150.0)   # its last layer / insert
            m["plays_seed"] = rs_.randrange(1 << 30)       # 2026-12-14: which songs this session already played (feedback.plays)
            if NS:                                         # 2026-12-19: the last hit is state now, not a random number: a recorded
                SI.synth(m, m["since_accent"], rs_s.random(), DEC)   # moment has none (or, for a share, one it is also shown)
    if MB.ON:                                                 # which blends it used lately (this run's own replays bring the true ones)
        real = [dict(m) for m in real]
        n_ = sum("used" in m for m in real)
        for m in real:
            if "used" not in m:
                MB.synth(m)
        rep["blends used lately: decisions with a true history, a made-up one"] = [int(n_), int(len(real) - n_)]
    if NS:                                                    # how old the mission is at each decision (rollouts bring their own)
        real = [dict(m) for m in real]
        first_ = {}
        for nm_, rows_ in miss:
            if rows_:
                first_.setdefault(nm_, []).append((float(rows_[0]["t"]), float(rows_[-1]["t"])))
        for m in real:
            if not m.get("ro") and "mis_s" not in m:
                tg_ = float(m.get("tg", -1e9))
                m["mis_s"] = next((tg_ - a_ for a_, b_ in first_.get(m["src"].split("@")[0], ()) if a_ <= tg_ <= b_), 1e9)
        rep["state inputs"] = {"columns": list(SI.COLS), "moments with a state of their own (rollouts)": int(sum("lanes" in m or "runs" in m for m in real)),
                               "recorded moments given a made-up hit (CONDUCTOR_STATE_SYNTH)": SI.SYNTH}
    end_tab = {}
    if NEND:                                                  # 2026-12-18: the mission ends (victory cutscene, results screen)
        if os.environ.get("CONDUCTOR_FREE", "0") != "1":
            raise SystemExit("CONDUCTOR_MISSION_END needs CONDUCTOR_FREE=1 (its targets read the moves' feedback.table)")
        end_tab = ME.table({m["src"].split("@")[0] for m in real})
        real = [dict(m) for m in real]
        for m in real:
            e_ = ME.end_of(end_tab, m)
            if e_ is not None:
                m["end_e"] = e_
                m["end"] = ME.feats(float(m["tg"]), e_["t_v"], e_["t_r"], e_["t_out"], TMAX, ST.TICK, DEC)   # (TICK is local to run)
        rep["mission ends"] = {"found": int(sum(len(v) for v in end_tab.values())),
                               "unseen (never trained on)": int(sum(e["unseen"] for v in end_tab.values() for e in v)),
                               "moments inside one": int(sum("end" in m for m in real))}
    moms = ST.augment(real, copies, seed=1) if copies else real
    if tsw.MARK_COPIES and copies:                            # C4: every made-up copy knows its own time warp (marks, rest bars)
        rep["made-up copies that know their time warp"] = TG.set_warps(moms, copies, 1)
    from . import known as KN
    Fo_known = None
    if KN.ON:                                                 # 2026-12-27: from here on the teachers read what could be known then
        if not NFC:
            raise RuntimeError("CONDUCTOR_KNOWN needs the forecast (CONDUCTOR_FORESEE=1)")
        Fo_known = FS.for_moments(fore_ck, miss, moms, every_s, t_of=(lambda m: m.get("tg")) if ROUNDS else None)
        from . import feedback as FB_K
        FB_K.set_future(miss)
        FB_K.set_hub(miss)
        moms = KN.views(moms, Fo_known, _hold_recordings())
        rep["teachers read only what could be known (moments, with a forecast)"] = [len(moms), int((np.abs(Fo_known).sum((1, 2)) > 0).sum())]
        print("known:", rep["teachers read only what could be known (moments, with a forecast)"], flush=True)
    if NEND:                                                  # the crowd level the teachers read: build, drop, ease out
        for m in moms:
            if "end_e" in m:
                m["_crowd"] = ME.level(m, m["end_e"], ST.crowd_curve(dict(m, _crowd=None)), ST.TICK, DEC)
    for m in real:
        m["aug"] = False
    rid = torch.tensor([m["rid"] for m in moms], device="cuda")
    by_rid = [[] for _ in real]
    for i_, m_ in enumerate(moms):
        by_rid[m_["rid"]].append(i_)
    from . import tiers as TI_
    A = 21 + N_DJ + N_JUMP + N_LEAD + len(IN_TAGS) * len(IN_JOINS) + k_songs * len(JOINS) + N_CUT + (TI_.N_MOVES if TI_.ON else 0) + SI.N_BACK + AH.N_MOVES + MB.N_MORE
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
    Ed = None
    if NEND:                                                  # mission-end inputs (zero everywhere else)
        Ed = torch.zeros(len(moms), TMAX, NEND, dtype=torch.float16, device="cuda")
        ie_ = [i for i, m in enumerate(moms) if "end" in m]
        if ie_:
            Ed[torch.tensor(ie_, device="cuda")] = torch.tensor(np.stack([moms[i]["end"] for i in ie_])).cuda().half()
    Sd = SI.state_tensor(real, TMAX, ST.TICK, DEC) if NS else None       # the state inputs, per real moment (a made-up copy
    Ad = None                                                            # of the game keeps its real one's music and state)
    if NAIR:                                                  # the airlock / start-zone inputs (zero where a recording has no zones)
        Ad = AL.feats_batch([m["src"].split("@")[0] for m in real], [float(m.get("tg", -1e9)) for m in real],
                            AL.table(names={m["src"].split("@")[0] for m in real}), TMAX, ST.TICK, DEC)
        rep["airlock inputs: moments with zone telemetry (share)"] = round(float((Ad[..., 3].amax(1) > 0).float().mean()), 4)
    # 2026-12-11 user (24 GB card): the candidate store lives in system RAM; only each batch goes to the GPU (~15 MB,
    # ~1 ms over PCIe). Pass 9 filled VRAM to 24.1/24.5 GB and spilled into shared memory: 100% "busy" at 100 W.
    need = len(real) * A * TMAX * (NA + 12 + NEV) / 2 ** 20
    rep["candidate store MB (system RAM)"] = round(need)
    fm = free_mb()
    rep["free VRAM at start MB"], rep["polite (Parsec running)"] = fm, polite
    import psutil
    if need > psutil.virtual_memory().available / 2 ** 20 - 6000:
        raise RuntimeError(f"not enough free system RAM for the candidate store ({need:.0f} MB); lower songs per round")
    def recap():                                            # hard cap, always: never spill into shared memory
        fm = free_mb() or 0
        cap = (torch.cuda.memory_reserved() + (fm - headroom) * 2 ** 20) / torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(max(0.05, min(0.95, cap)))
        rep["polite memory cap MB"] = round(cap * torch.cuda.get_device_properties(0).total_memory / 2 ** 20)
    recap()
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
        Qe = pad_e(Qe, NE)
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
    if tsw.MATCH_EARN:                                        # C2: no weight unless it orders pairs it never saw (0.56 before)
        acc_, inf_ = TG.match_earns(fe(Qe), Q["sets"], full=True)
        rep["song-match teacher: does it earn its weight"] = dict(inf_, **{
            "held-out pairs ordered as rated (5 folds of the training half)": round(acc_, 3), "needs more than": 0.6,
            "w_match": w_match if acc_ > 0.6 else 0.0})
        if not acc_ > 0.6:
            w_match = 0.0
    rids = np.array([m["rid"] for m in moms])
    def likely(k):                                            # every moment with its k-th likely future (nn/known.py)
        for m in moms:
            v_ = KN.draw(m, k)
            if NEND and "end_e" in v_:
                v_["_crowd"] = ME.level(v_, v_["end_e"], ST.crowd_curve(dict(v_, _crowd=None)), ST.TICK, DEC)
            yield v_
    if KN.ON:
        two_k = [np.array([(ST.game_level(v_), move_belongs(v_)) for v_ in likely(k)], np.float32) for k in range(KN.DRAWS)]
        LgK = np.stack([x[:, 0] for x in two_k])
        Lg, mv = np.mean([x[:, 0] for x in two_k], 0), np.mean([x[:, 1] for x in two_k], 0) >= 0.5
    else:
        Lg = np.array([ST.game_level(m) for m in moms], np.float32)
        LgK = Lg[None]
        mv = np.array([move_belongs(m) for m in moms])
    may = np.array([may_change(m) for m in moms])
    from . import gpu_routes as GRF
    if GRF.FREE:
        from . import feedback as FB
        from .. import sections as SECF
        SECF.load()
        W_FB = float(os.environ.get("CONDUCTOR_W_FB", "1.5"))
        if FB.REST_SPAN or FB.P24 or os.environ.get("CONDUCTOR_FB_ROUGH_PLACES", "0") == "1":   # 2026-12-19: what the recordings hold after
            FB.set_future(miss)                                                       # each decision (teachers only)
        if FB.P24:                                            # 2026-12-20 pass 24: the calm hub stretches (FLAGS_A "hub")
            FB.set_hub(miss)
            if FB.HUB:                                        # ... and the net's "in the hub" input (feedback.table; live: the director)
                for m_ in real:
                    m_["hub"] = FB.hub_calm(m_)                # (the same test the game uses)
                if FB.LOOP:                                    # 2026-12-21: made-up copies share their real moment's inputs: its flag too
                    hub_of_ = {m_["rid"]: m_["hub"] for m_ in real}
                    for m_ in moms:
                        m_["hub"] = hub_of_[m_["rid"]]
        FLG =np.array([FB.flags(m) for m in moms], np.float32)
        FLK = [FLG] + [np.array([FB.flags(v_) for v_ in likely(k)], np.float32) for k in range(1, KN.DRAWS)] if KN.ON else [FLG]
        if FB.P24:
            fa_ = FLG[:, FLG.shape[1] - len(FB.FLAGS_A):]
            real_ = np.array([not m.get("aug") for m in moms], bool)
            rep["pass 24 flags (real moments)"] = {
                "next part won't fit as it arrives (share)": round(float((fa_[real_, 0] <= FB.HOT_S).mean()), 4),
                "ran into a part that doesn't fit (share)": round(float((fa_[real_, 2] > 0.5).mean()), 4),
                "in the hub (share)": round(float((fa_[real_, 4] > 0.5).mean()), 4),
                "crowd +/-12 (share)": round(float((fa_[real_, 6] > 0.5).mean()), 4)}
            print("pass 24 flags:", rep["pass 24 flags (real moments)"], flush=True)
            if FB.LOOP:                                       # 2026-12-21 pass 25 (CONDUCTOR_FB_LOOP)
                lw_ = FB.loop_wanted(FB.loop_part(FLG), fa_)
                rep["pass 25 flags (real moments)"] = {
                    "a part that doesn't fit starts within the window (or was just run into; share)": round(float(lw_[real_].mean()), 4),
                    "the last move ended less than 8 s ago (share)": round(float((FB.loop_part(FLG)[real_, 0] < 8).mean()), 4)}
                print("pass 25 flags:", rep["pass 25 flags (real moments)"], flush=True)
        va_first = np.array([i for i, m in enumerate(moms) if not m.get("aug")])[:20000]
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
        tm0 = time.time()
        cands, mdig, kept = _moves(real, k_songs, r)
        print(f"move list: {'from disk' if kept else 'built and saved'}, {time.time() - tm0:.0f} s", flush=True)
        rep.setdefault("move list s", []).append(round(time.time() - tm0, 1))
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
        h_ = hashlib.sha1(repr((RCACHE_V, jkey, seam_src, J2.remap_on(), ears, NEV, TMAX, A, [m["T"] for m in real], float(cal.double().sum()),
                                [inspect.getsource(f_) for f_ in (candidates, dj_stems, seam_scores, _seam_net, _action,
                                                                  G.render_batch, G.features_batch, EF.ticks)],
                                [os.path.getmtime(f_) for f_ in sorted(glob.glob(os.path.join(HERE, "models", "*")) +
                                                                       glob.glob(os.path.join(HERE, "cache", "nn", "*student*")) +
                                                                       [EF.PKL]) if os.path.isfile(f_) and "conductor_net" not in f_])
                                + (mdig,) + (("heard", FT.ON, NH.digest() if NH.ON else ""),) * bool(FT.ON or NH.ON)).encode())
        if KN.ON and ears:                                    # the judge's readings are stored with the sounds and read these strips
            h_.update(b"known" + np.stack([m["game"] for m in moms]).tobytes())
        rkey = h_.hexdigest()[:16]
        rdir = os.path.join(RCACHE, f"round_{rkey}")
        alias = os.path.join(RCACHE, f"same_{rkey}.txt")          # renders adopted (and checked) for this key before
        if os.path.exists(alias) and os.path.exists(os.path.join(open(alias).read(), "done")):
            rdir = open(alias).read()
        hit = os.path.exists(os.path.join(rdir, "done"))
        adopt = os.environ.get("CONDUCTOR_RCACHE_ADOPT")         # a cache dir made by the same moves under an older key
        if not hit and adopt and r == 0 and not (KN.ON and ears) and os.path.exists(os.path.join(adopt, "done")):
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
        Zh = torch.zeros(len(real), A, NH.NCOL, dtype=torch.float32) if NH.ON else None       # what it hears in each join
        Lo = np.zeros((len(real), A), np.float32) if FT.ON else None                          # s without bass from each move on
        own_ear = NH.load("cuda") if NH.ON else None
        more_ = lambda sl: {**({"Zh": Zh[sl].clone()} if NH.ON else {}), **({"Lo": Lo[sl].copy()} if FT.ON else {})}
        E = torch.tensor(np.stack([e_rows(m, cs, NE) for m, cs in zip(real, cands)]).astype(np.float32)).cuda()
        E = pad_e(E, NE)                                      # (the hearing's columns are filled in after the renders)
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
        # half-done renders: a piece on disk every few minutes; a run that died goes on after the last whole piece
        pdir = os.path.join(RCACHE, f"part_{rkey}")
        start, saved = 0, 0
        mis_of = lambda a_, b_: [i_ for p_ in range(a_, b_) for i_ in by_rid[p_]]

        def save_part(a_, b_):
            try:
                os.makedirs(pdir, exist_ok=True)
                f_ = os.path.join(pdir, f"{a_:07d}.pt")
                torch.save({"to": b_, "Ac": Ac[a_:b_].clone(), "Hh": Hh[a_:b_].clone(), "Ev": Ev[a_:b_].clone(), "Mk": Mk[a_:b_].cpu(),
                            "SS": SS_[a_:b_].copy(), "VJ": VJ_[:, :, mis_of(a_, b_)] if ears else None, **more_(slice(a_, b_))}, f_ + ".tmp")
                os.replace(f_ + ".tmp", f_)
                return True
            except Exception as ex_:                              # a full disk must not cost the training
                print(f"render piece not saved: {ex_!r}", flush=True)
                return False
        if not hit:
            while os.path.exists(f_ := os.path.join(pdir, f"{start:07d}.pt")):
                pt_ = torch.load(f_, weights_only=False)
                a_, b_ = start, pt_["to"]
                Ac[a_:b_], Hh[a_:b_], Ev[a_:b_], SS_[a_:b_] = pt_["Ac"], pt_["Hh"], pt_["Ev"], pt_["SS"]
                Mk[a_:b_] = pt_["Mk"].cuda()
                if NH.ON:
                    Zh[a_:b_] = pt_["Zh"]
                if FT.ON:
                    Lo[a_:b_] = pt_["Lo"]
                if ears:
                    VJ_[:, :, mis_of(a_, b_)] = pt_["VJ"]
                start = b_
            if start:
                print(f"renders: going on from moment {start} of {len(real)}", flush=True)
        saved, t_part = start, time.time()
        rc, c0 = 128, start
        # 2026-12-21: a move that cannot be made is a "stays" row, so ~44 % of the timelines are exact copies: each different
        # one is played, heard and judged once and the result copied. The first piece is done both ways and compared.
        dd = {"on": os.environ.get("CONDUCTOR_DEDUP", "1") == "1", "checked": False, "all": 0, "played": 0}

        def play_part(c0, ch, rc):
            part = list(range(c0, min(len(real), c0 + ch)))
            fl = [c for i in part for c in cands[i]]
            first_, inv_ = same_rows([c[1] for c in fl]) if dd["on"] else (list(range(len(fl))), list(range(len(fl))))
            one = [fl[i][1] for i in first_]                            # the different timelines; row j of fl is one[inv_[j]]
            inv = torch.tensor(inv_, device="cuda")
            P = G.render_batch(one, 30.5, chunk=min(rc, 32) if pol() else rc)
            if dd["on"] and not dd["checked"]:
                few = list(range(min(len(fl), 2 * A)))                  # two moments, every row on its own, against the copies
                Pa = G.render_batch([fl[i][1] for i in few], 30.5, chunk=min(rc, 32) if pol() else rc)
                Ha, Hb = G.features_batch(Pa, TMAX), G.features_batch(P[inv[few]], TMAX)
                off_ = float((Ha - Hb).abs().max())
                del Pa, Ha, Hb
                dd["checked"] = True
                print(f"identical moves played once: largest difference to playing them all {off_:.2g} (dB)", flush=True)
                rep.setdefault("identical moves played once: largest difference (dB)", []).append(off_)
                if off_ > 0.05:                                         # not the same sound: the old way, for all of them
                    dd["on"] = False
                    del P
                    return play_part(c0, ch, rc)
            sel = xf.repeat(len(part)).tolist()
            ss = torch.zeros(len(fl), device="cuda")
            if any(sel):
                js_ = [j for j, s in enumerate(sel) if s]
                pair = {}                                               # (timeline, change point): scored once
                if JOIN_EAR:                                            # where it begins and how long it lasts, read from the timeline
                    from .join_ear import span
                    at_ = {}
                    to_ = torch.tensor([pair.setdefault((inv_[j], *at_.setdefault((inv_[j], fl[j][4]), span(fl[j][1], fl[j][4]))), len(pair)) for j in js_], device="cuda")
                else:
                    to_ = torch.tensor([pair.setdefault((inv_[j], fl[j][4]), len(pair)) for j in js_], device="cuda")
                pr_, sc_ = list(pair), []
                for q0 in range(0, len(pr_), 96):                       # never a second copy of everything played
                    sc_.append(seam_scores(seam, P[torch.tensor([p[0] for p in pr_[q0:q0 + 96]], device="cuda")],
                                           [p[1] for p in pr_[q0:q0 + 96]], dur=[p[2] for p in pr_[q0:q0 + 96]] if JOIN_EAR else None))
                ss[torch.tensor(js_, device="cuda")] = torch.cat(sc_)[to_]
            if NH.ON:                                 # the net's own hearing (nn/net_ear.py): the same call as the game's
                Zh[c0:c0 + len(part)] = NH.hear(own_ear, P, fl, inv_).view(len(part), A, -1).cpu()
            if FT.ON:                                 # teachers: how long the bass is gone, from each move's own sound
                Lo[c0:c0 + len(part)] = FT.low(P, fl, inv_).reshape(len(part), A)
            H = G.features_batch(P, TMAX)[inv].view(len(part), A, TMAX, 6)
            if ears:                                  # MERT student on the rendered audio, aligned as _clip_mel does
                nT = max(1, int(P.shape[1] / G.FPS / S_TICK))
                SFc = torch.zeros(len(one), TMAX, 48, device="cuda")
                with torch.no_grad():
                    for k0 in range(0, len(one), 64):
                        lx = torch.log(P[k0:k0 + 64].float().clamp_min(0) + 1e-4).transpose(1, 2)        # (b, 80, F)
                        lx = torch.nn.functional.interpolate(lx, size=nT * S_SUB, mode="linear", align_corners=False)
                        xs_ = torch.full((len(lx), 80, TMAX * S_SUB), float(np.log(1e-4)), device="cuda")
                        w_ = min(nT, TMAX) * S_SUB
                        xs_[..., :w_] = lx[..., :w_]
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            SFc[k0:k0 + 64] = stu((xs_ - s_mu) / s_sd).float()
                        del lx, xs_
                SFc = (SFc * e_w + e_b)[inv].view(len(part), A, TMAX, 48)
            del P
            H[..., :5] = H[..., :5] * cal[:, 0] + cal[:, 1]
            T = torch.tensor([real[i]["T"] for i in part], device="cuda")
            live = torch.arange(TMAX, device="cuda")[None] < T[:, None]
            H[..., 5] = live[:, None].float()
            H[..., :5] *= live[:, None, :, None].float()
            fa_, ia_ = same_rows([(c[2], c[3]) for c in fl]) if dd["on"] else (list(range(len(fl))), list(range(len(fl))))
            Ac[c0:c0 + len(part)] = torch.tensor(np.stack([_action(fl[i][2], fl[i][3], "", TMAX) for i in fa_])).to(torch.uint8)[ia_] \
                .view(len(part), A, TMAX, -1)
            Hh[c0:c0 + len(part)] = H.half().cpu()
            Mk[c0:c0 + len(part)] = live
            if NEV:
                Ev[c0:c0 + len(part)] = EF.ticks(one, TMAX)[inv].view(len(part), A, TMAX, NEV).cpu()
            dd["all"], dd["played"] = dd["all"] + len(fl), dd["played"] + len(one)
            SS_[part] = ss.view(len(part), A).cpu().numpy()
            if ears:                                  # judge every moment (incl. made-up copies) of these renders now
                SFc = SFc * live[:, None, :, None].float()
                Ac_, Hh_ = Ac[c0:c0 + len(part)].cuda().float(), Hh[c0:c0 + len(part)].cuda().float()
                mis = [i_ for p_ in part for i_ in by_rid[p_]]
                loc = torch.tensor([j_ for j_, p_ in enumerate(part) for _ in by_rid[p_]], device="cuda")
                Xj = torch.cat([Gm[torch.tensor(mis, device="cuda")][:, None].expand(-1, A, -1, -1), J2.judge_action(Ac_[loc]), Hh_[loc], SFc[loc]], -1)
                vv_, vt_ = judge_raw(Xj.reshape(len(mis) * A, TMAX, -1), live[loc].repeat_interleave(A, 0))
                VJ_[0][:, mis] = vv_.view(len(judges), len(mis), A).half().cpu()
                VJ_[1][:, mis] = vt_.view(len(judges), len(mis), A).half().cpu()
                del SFc, Ac_, Hh_, Xj
            return part, fl

        while not hit and c0 < len(real):
            try:
                part, fl = play_part(c0, ch, rc)
            except torch.OutOfMemoryError:                        # other programs' memory comes and goes: take what is free
                part = None                                       # now, or go on in smaller pieces
            if part is None:
                torch.cuda.empty_cache()
                recap()
                rc, ch = (rc // 2, ch) if rc > 16 else (rc, ch // 2)
                if ch < 1:
                    raise RuntimeError("not even one moment fits in the free GPU memory")
                print(f"out of GPU memory (rendering): {ch} moments, {rc} moves at a time from here", flush=True)
                continue
            if time.time() - t_part > 180 and save_part(saved, c0 + len(part)):
                saved, t_part = c0 + len(part), time.time()
            pace()
            el = time.time() - tr0
            rate = round((c0 + len(part) - start) * A / max(el, 1e-6))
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
            c0 += len(part)
        if dd["all"]:
            rep.setdefault("moves that had to be played (share)", []).append(round(dd["played"] / dd["all"], 3))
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
            if NH.ON:
                Zh = ld("Zh")
            if FT.ON:
                Lo = ld("Lo")
            if adopt and rdir == adopt:                # an older key: the moves must really be the same ones
                some = np.linspace(0, len(real) - 1, min(1500, len(real))).astype(int)      # all of them took 20 minutes
                same = np.zeros(len(some), bool)
                for q_, i_ in enumerate(some):
                    cs = cands[i_]
                    a_ = torch.tensor(np.stack([_action(c[2], c[3], "", TMAX) for c in cs])).view(A, TMAX, -1).to(torch.uint8)
                    same[q_] = bool(torch.equal(a_, Ac[i_]))
                pick_ = np.linspace(0, len(real) - 1, min(150, len(real))).astype(int)
                ev_ = np.array([bool(torch.equal(EF.ticks([c[1] for c in cands[i_]], TMAX).view(A, TMAX, NEV).cpu().to(Ev.dtype),
                                                 Ev[i_])) for i_ in pick_]) if NEV else np.ones(1, bool)
                msg = (f"adopted renders: moves identical for {same.mean():.4f} of {len(some)} moments checked, "
                       f"song events identical for {ev_.mean():.4f} of {len(pick_)} checked")
                print(msg, flush=True)
                rep["render cache"].append(msg)
                if same.mean() < 0.995 or ev_.mean() < 0.98:
                    raise SystemExit("the adopted renders are not these moves")
                with open(alias, "w") as fh_:
                    fh_.write(os.path.abspath(rdir))
            if ears:
                VJ_ = ld("VJ")
        else:                                         # one file per tensor (bounded RAM); "done" marks it complete
            try:
                os.makedirs(rdir, exist_ok=True)
                for n_, v_ in (("Ac", Ac), ("Hh", Hh), ("Mk", Mk), ("Ev", Ev), ("SS", SS_)) + ((("VJ", VJ_),) if ears else ()) + \
                        ((("Zh", Zh),) if NH.ON else ()) + ((("Lo", Lo),) if FT.ON else ()):
                    torch.save(v_.cpu() if torch.is_tensor(v_) else v_, os.path.join(rdir, n_ + ".pt"))
                open(os.path.join(rdir, "done"), "w").close()
                shutil.rmtree(pdir, ignore_errors=True)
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
        if NH.ON:
            del own_ear
            E[..., NE - NH.NCOL:] = Zh.cuda()
            rep["joins the net hears (share of moves)"] = round(float((Zh.abs().sum(-1) > 0).float().mean()), 3)
        if FT.ON:
            R["Lo"] = Lo
            rep["moves that take the bass out for over a second (share)"] = round(float((Lo > FT.SAG_FREE_S).mean()), 4)
        R.update(Ac=Ac, Hh=Hh, Mk=Mk, E=E, Ev=Ev)

        # the teachers' verdict: judge + intensity fit everywhere; SeamNet only ranks crossfades; song match on song changes
        tr0 = time.time()
        if not ears:                                  # without ears the judge scores after the renders, as before
            SJ_ = np.zeros((len(moms), A), np.float32)
        if tsw.SHRINK and not ears:                   # (C2 needs every copy's own reading, not only their mix)
            VS_ = torch.zeros(len(judges), len(moms), A, dtype=torch.float16)
        for c0 in (range(0) if ears else range(0, len(moms), ch)):
            ix = torch.arange(c0, min(len(moms), c0 + ch), device="cuda")
            Xc, lv_, _ = build_j(ix, for_judge=True)
            SJ_[c0:c0 + len(ix)] = judge(Xc.reshape(len(ix) * A, TMAX, -1), lv_.repeat_interleave(A, 0), rows=True).view(len(ix), A).cpu().numpy()
            if tsw.SHRINK:
                vv_, vt_ = judge_raw(Xc.reshape(len(ix) * A, TMAX, -1), lv_.repeat_interleave(A, 0))
                VS_[:, c0:c0 + len(ix)] = (vv_ if judge_head == "verdict" else vt_).view(len(judges), len(ix), A).half().cpu()
            pace()
        Rrel_ = None
        if J2.rel_on():                               # C5 (CONDUCTOR_JUDGE_RELIABILITY=1): keep's reading + r x (move's - keep's), r per move family
            Rrel_, Krel_ = J2.reliability_matrix([cands[m_["rid"]] for m_ in moms])
            SJ_ = J2.reliability_blend(SJ_, Rrel_, Krel_)
        if tsw.SHRINK:                                # C2: each reading counts for as much as the copies can be trusted on it
            emp_s = np.array([[c[0].endswith("stays)") for c in cs] for cs in cands])
            V_src = VJ_[0 if judge_head == "verdict" else 1] if ears else VS_
            if Rrel_ is not None:
                V_src = J2.reliability_blend(V_src, Rrel_, Krel_)
            ZJ_, zi_ = TG.shrink_all(V_src, ~emp_s[rids], "cuda")
            rep.setdefault("judge shrunk by its own reliability (W_JUDGE %g)" % tsw.W_JUDGE, []).append(zi_)
            del emp_s
        rep.setdefault("judge on all moments s", []).append(round(time.time() - tr0, 1))
        if agree_k:
            rep.setdefault("judge agrees (share of moments)", []).append(round(float(np.mean(agree_log)) if agree_log else 0.0, 3))
            agree_log.clear()
        mis = np.mean([np.abs(Lm[rids] - l_[:, None]) for l_ in LgK], 0) if len(LgK) > 1 else np.abs(Lm[rids] - Lg[:, None])
        ssz = np.zeros_like(SS_)
        if xfn.any():
            s_ = SS_[:, xfn]
            ssz[:, xfn] = (s_ - s_.mean(1, keepdims=True)) / (s_.std() + 1e-6)
            from . import cohere as CH
            if CH.ON or JOIN_EAR:                                 # HOW to join, not whether: each kind of move against its own kind
                ssz = CH.centred(SS_, joins, [[c[0] for c in cs] for cs in cands])
                rep["join teacher (24 s): spread within a kind of move"] = round(float(ssz[ssz != 0].std()), 3)
        chg = (E[..., 0] > 0.5)
        msc = (fe(E) @ wm).masked_fill(~chg, 0.0).cpu().numpy()
        chn = chg.cpu().numpy()
        mz = np.zeros_like(msc)
        if chn.any():
            mz[chn] = (msc[chn] - msc[chn].mean()) / (msc[chn].std() + 1e-6)
        S = z(SJ_) + w_seam * ssz[rids] - w_level * z(mis) + w_match * mz[rids]
        if tsw.SHRINK:                                            # (no spread penalty, no agree-only: the shrinking is both)
            S = (tsw.W_JUDGE * ZJ_ + w_seam * ssz[rids] - w_level * z(mis) + w_match * mz[rids]).astype(S.dtype)
        if MB.ON:                                                 # 2026-12-25: the very blend it used a moment ago: settles near-ties
            wr_ = E[..., NE_BASE + FB.C[MB.COL]].cpu().numpy()
            S = (S + MB.repeat(wr_)[rids]).astype(S.dtype)
            rep["blends used a moment ago: share of moves marked down, mean cost there"] = [round(float((wr_ > 0).mean()), 4), round(float(MB.repeat(wr_[wr_ > 0]).mean()), 3) if (wr_ > 0).any() else 0.0]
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
            if KN.ON:
                kv_ = {m_["rid"]: m_ for m_ in moms if not m_.get("aug")}
                real_e = [kv_[r_] for r_, _ in ent_l]
            ent_r = np.array([r_ for r_, _ in ent_l])
            RX = np.zeros((len(ent_l), A), np.float32)
            dj_ban = np.zeros((len(ent_l), A), bool)
            tag_of = lambda nm: next((t for t in IN_TAGS if f" {t} -> " in nm), None)   # moment blends in
            ins = np.isin(joins, list(IN_LABELS))
            jp = joins == "jump point"
            for i, (m, cs) in enumerate(zip(real_e, cands_e)):
                up_ev, down_ev, shs = ent_l[i][1]
                # a plain quick-fade jump only when nothing blends better (CONDUCTOR_JUMP_BLEND: the ones built as blends are blends)
                RX[i, jp & np.array([SI.plain_jump(c_) and not (AH.LP.ON and "(~" in c_[0]) for c_ in cs]) if SI.JUMP_BLEND else jp] = -JUMP_PEN
                #                                               (the straight loops of nn/ahead.py are as good as a blend: 2026-12-21 user)
                # 2026-12-11 pass 10 (G7/G8): pass 9 stripped the melody mid-horde and mid-boss with "drums build 4 bars"
                # (132/188 low-melody crowd ticks, 49/62 not-full boss ticks). In the 8 s the move plays: 15+ near ->
                # no DJ move that pulls the melody; boss -> no DJ move at all. Overrides any reaction credit below.
                def ahead_(m):
                    gw = m["game"][k_dec:k_dec + int(8.0 / D_TICK) + 1]
                    return (len(gw) and float(FT.near(m)[k_dec:k_dec + int(8.0 / D_TICK) + 1].max()) >= 15.0,
                            len(gw) and bool(((gw[:, 3] > 0.5) | (gw[:, 8] > 0.5)).any()))
                crowd_up, boss_on = ahead_(m) if not KN.ON else \
                    (np.mean([ahead_(KN.draw(m, k_)) for k_ in range(KN.DRAWS)], 0) >= 0.5).tolist()      # (in at least half of the likely futures)
                if crowd_up or boss_on:
                    for a_, c in enumerate(cs):
                        if c[0].startswith("dj: ") and (boss_on or c[0][4:].startswith(("drums build", "beat only"))):
                            if os.environ.get("CONDUCTOR_GOALS_1219", "0") == "1":   # 2026-12-19: a remix of 2 bars or less is allowed in a
                                try:                              # crowd; at a boss only the build / drop kind (never calm)
                                    L_ = int(c[0].rsplit(" ", 2)[1])
                                except (IndexError, ValueError):
                                    L_ = 99
                                if L_ <= 2 and (not boss_on or c[0][4:].startswith(("drums build", "drums out"))):
                                    continue
                            dj_ban[i, a_] = True
                if not (up_ev or down_ev):
                    continue
                # 2026-12-14 user: "if we react to everything, the music would just be mental": a kill burst may be answered
                # (the wins below), only the crowd really changing must be
                RX[i, 0] = -1.0 if shs or not GR.FREE else 0.0    # something happened: doing nothing loses
                for a_, c in enumerate(cs):
                    if c[0].endswith("stays)"):                   # nothing happens in this slot: no credit
                        continue
                    t_ = tag_of(c[0]) if ins[a_] else None
                    if t_ == "hot":
                        RX[i, a_] = 1.0 if up_ev else -0.5
                    elif t_ == "calm":
                        RX[i, a_] = 1.0 if down_ev else -0.5
                    elif c[0].startswith("dj: ") and REACT_STEMS:  # 2026-12-11 user: DJ moves are THE reaction
                        kind, L = c[0][4:].rsplit(" ", 2)[0], int(c[0].rsplit(" ", 2)[1])
                        if up_ev:                                 # drop out for a bar or two, slam back on the hit
                            RX[i, a_] = {"drums out": 1.0, "melody only": 1.0, "drums build": 0.7}.get(kind, 0.0) if L <= 2 \
                                else 0.0                          # 2026-12-11 pass 10: no 4-bar builds (pass 9 spammed them)
                        else:                                     # cleared: strip it back and let it breathe
                            RX[i, a_] = {"melody only": 1.0, "drums out": 1.0, "beat only": 0.7}.get(kind, 0.0) if L >= 4 else 0.3
                    elif c[6] == "own build/bridge" and DJ_STEMS:
                        RX[i, a_] = 1.0 if up_ev else 0.0         # the song's own build-up into a hotter part
                    elif c[6] == "stem remix" and down_ev and not SI.is_back(c):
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
            # 2026-12-13 user: "you wouldn't want to go from a peak to a calm, you want to go from a peak to a bridge or a
            # breakdown". Out of an intense part: a calm landing loses, a bridge / breakdown / build wins when it clears.
            W_SOFT = float(os.environ.get("CONDUCTOR_W_SOFT", "0") or 0)
            # 2026-12-13 user: a song whose best parts are skirmish ones "absolutely should not be used for hordes or fights",
            # and may be left early. With a horde on: landing on anything below a horde part loses, and so does staying
            # in a song that has none; getting to a horde / peak part wins.
            W_BIG = float(os.environ.get("CONDUCTOR_W_BIG", "2" if GR_.BIG else "0") or 0)
            # 2026-12-13 user: no ducking in answer to the game unless it spans whole bars. A stem move that starts off
            # the bar or lasts less than one loses (it only used to earn nothing).
            W_DUCK = float(os.environ.get("CONDUCTOR_W_DUCK", "1.5" if GR_.BIG else "0") or 0)
            n_big, n_duck = [0, 0, 0], 0
            from .. import sections as SEC
            if W_SOFT:
                SEC.load()
            sk = lambda key, t: SEC.kind_of(key, GR_.role_at(st_all[key], t), t) if key in st_all else None
            n_soft = [0, 0, 0]
            for i, (m, cs) in enumerate(zip(real_e, cands_e)):
                hot_now = bool(W_SOFT) and sk(m["key"], m["pdec"]) == "hot"
                n_soft[0] += hot_now
                up_ev, down_ev, shs = ent_l[i][1]
                st_cur = st_all.get(m["key"])
                npre = len(m["pre"])
                may_i = may_change(m)
                tier_now = TIER_UP.get(GR_.role_at(st_cur, m["pdec"]), 0) if st_cur else 0
                big_i = bool(W_BIG) and st_cur is not None and horde_on(m) and not boss_now(m)
                n_big[0] += big_i
                if big_i and tier_now < 3:
                    RX[i, 0] = -W_BIG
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
                    if hot_now and land is not None and c[6] not in ("keep", "stem remix"):
                        to_ = sk(land.get("key"), land["at"] + (ct - land["t0"]) * land.get("rate", 1.0) + 0.3)
                        if to_ == "calm":
                            RX[i, a_] = -W_SOFT
                            n_soft[1] += 1
                        elif to_ == "bridge" and down_ev:
                            RX[i, a_] = max(RX[i, a_], 0.0) + 0.75 * W_SOFT
                            n_soft[2] += 1
                    if big_i and land is not None and land.get("key") in st_all and c[6] not in ("keep", "stem remix"):
                        t_in = land["at"] + (ct - land["t0"]) * land.get("rate", 1.0) + 0.05
                        if TIER_UP.get(GR_.role_at(st_all[land["key"]], t_in), 0) >= 3:
                            RX[i, a_] = max(RX[i, a_], 0.0) + (W_BIG if tier_now < 3 else 0.0)
                            n_big[1] += 1
                        else:
                            RX[i, a_] = -W_BIG
                            n_big[2] += 1
                    if W_DUCK and c[6] == "stem remix" and not SI.is_back(c) and c[2].get("layers") and st_cur is not None and len(st_cur["db"]) > 8:
                        l0, l1 = float(c[2]["layers"][0]["t0"]), float(c[2]["layers"][0]["t1"])
                        bar_ = float(np.median(np.diff(st_cur["db"])))
                        if l1 - l0 < 0.9 * bar_ or not all(_on_db(m["key"], m["pdec"] + x_ - DEC) for x_ in (l0, l1)):
                            RX[i, a_] = -W_DUCK
                            n_duck += 1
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
            if W_SOFT:
                rep.setdefault("in an intense part: moments, moves into a calm part (lose), into a bridge as it clears (win)",
                               []).append(list(n_soft))
            if W_BIG:
                rep.setdefault("horde on: moments, moves onto a horde / peak part (win), onto less (lose)", []).append(list(n_big))
                rep.setdefault("stem moves off the bar or under a bar (lose)", []).append(n_duck)
            rep.setdefault("reaction credits dropped for landing mid-bar (share)", []).append(round(n_off / max(1, n_cred), 3))
            if DJ_STEMS:
                # 2026-12-11 user: reacting never earns more than sounding seamless; seamless AND reacting = double.
                # The reaction credit is scaled by how seamless the move is (SeamNet, 0..1; beat-grid stem moves = 1),
                # so a clunky reaction earns ~nothing on top, a seamless one earns as much again as its seam credit.
                q = np.where(xfn[None, :], 1.0 / (1.0 + np.exp(-2.0 * ssz)), 1.0) * np.ones_like(ssz)
                RX = np.where(RX > 0, RX * q[ent_r], RX)
            if FB.LOOP:                                       # 2026-12-21 pass 25: a kill burst or a surge is no reason for a move
                same_ = FB.stays_same(E[..., NE_BASE:].cpu().numpy())   # inside the song that stays at the same intensity: no credit
                RX = np.where(same_[ent_r] & (RX > 0), 0.0, RX)
            if FT.ON:                                         # 2026-12-25: drop-outs only while held; the part that fits may just go on
                def fits_(m, ev_):
                    st_ = st_all.get(m["key"])
                    tier = TIER_UP.get(GR_.role_at(st_, m["pdec"]), 0) if st_ else 0
                    return not needs_peak(m) if boss_now(m) else tier >= 3 if ev_[0] else tier <= 1
                rep.setdefault("reaction credits taken back: drop-outs with nothing held, staying on a part that fits", []).append(
                    list(FT.react(RX, ent_l, real, cands, fits_)))
            RX[dj_ban] = -1.5
            rep.setdefault("DJ moves banned (melody out in a crowd / any in a boss), share of DJ options", []).append(
                round(float(dj_ban.sum() / max(1, sum(c[0].startswith("dj: ") for c in cands[0]) * len(ent_l))), 3))
            S += w_react * RX[er]
            rep.setdefault("react targets (share of moments with a game event)", []).append(
                round(float((RX[er].max(1) > 0).mean()), 3))
        if teacher_only:                                          # the teachers' terms one by one (teacher_target.tune)
            R["terms"] = {"zj": (ZJ_ if tsw.SHRINK else z(SJ_)).astype(np.float16), "seam": ssz[rids].astype(np.float16),
                          "level": z(mis).astype(np.float16), "react": RX[er].astype(np.float16) if w_react else None,
                          "w_react": w_react, "rkey": rkey}
        # an empty slot ("none here: stays") is the same audio as keep: keep is the only way to do nothing
        S[np.array([[c[0].endswith("stays)") for c in cs] for cs in cands])[rids]] = -1e4
        if not GR.FREE:
            S[np.ix_(~may, np.isin(joins, list(SONG_CHANGE)))] = -1e4  # song changes only when allowed (may_change)
        else:                                                     # what the user asked for, as wins and losses
            emp = np.array([[c[0].endswith("stays)") for c in cs] for cs in cands])
            Tb = E[..., NE_BASE:NE_BASE + FB.N].cpu().numpy()
            if FB.HELD2:                                      # the teachers alone also know when each move is first heard
                Tb = np.concatenate([Tb, FB.heard_table(real, cands)], -1)
                if FT.ON:
                    Tb[..., -1] = R["Lo"]
            want_go = tsw.GO or tsw.PREFLIGHT or teacher_only     # C1: the rule points are kept apart from the judge's side
            S0_ = S.copy() if want_go else None
            ms_ = rs_ = es_ = mc_ = None
            for k0 in range(0, len(moms), 8192):
                q_ = rids[k0:k0 + 8192]
                s_, n_ = FB.score_over([F_[k0:k0 + 8192] for F_ in FLK], Tb[q_], emp[q_], W_FB)
                S[k0:k0 + 8192] += s_
            nall = FB.score(FLG[va_first], Tb[rids[va_first]], emp[rids[va_first]], W_FB)[1]
            rep.setdefault("your points: share of moments each is about", []).append(nall)
            R["emp"], R["Tb"] = emp, Tb
            rule_x = np.ones(len(moms), np.float32)              # 2026-12-19: how much the rule rewards count per moment
            if os.environ.get("CONDUCTOR_MARKS", "0") == "1":     # 2026-12-17: the user's mission marks (nn/mark_reward.py)
                from . import mark_reward as MR
                rm_ = MR.by_recording({m["src"].split("@")[0] for m in real})
                ms_, nm_ = MR.score(real, cands, Tb, DEC, rm_)
                not_aug_ = np.array([not m.get("aug") for m in moms], bool)
                S += ms_[rids] * not_aug_.astype(np.float32)[:, None]
                if MR.GOALS:                                      # 2026-12-19 "marks always win": where a mark has a move in
                    rule_x, dec_ = MR.marks_win(S, ms_, rids, not_aug_,   # reach, the rules' points come off (to RULE_W)
                                                lambda q_: FB.score_over([F_[q_] for F_ in FLK], Tb[rids[q_]], emp[rids[q_]], W_FB)[0])
                    if MR.OVERRIDE_ALL and dec_.any():            # 2026-12-19 user "override everything": where a mark decides,
                        q_ = np.flatnonzero(dec_)                 # only the mark counts (judge, seam, reaction credits off there)
                        S[q_] = ms_[rids[q_]]
                    R["marked"] = MR.in_stretch(real, rm_)[rids] & not_aug_
                    nm_ = dict(nm_, **{"decided by a mark (rules at x%g)" % MR.RULE_W: int(dec_.sum()),
                                       "in a marked stretch (oversampled x%g)" % MR.OVERSAMPLE: int(R["marked"].sum())})
                rep.setdefault("your marks", []).append(dict(nm_, weight=MR.W_MARK, moves_rewarded=int((ms_ > 0).sum()),
                                                             moves_penalised=int((ms_ < 0).sum())))
                if tsw.MARK_COPIES or tsw.MARK_X is not None:     # C4: the copies in a marked stretch get the mark target too
                    mc_ = TG.marks_on_copies(MR, S, rule_x, real, moms, cands, Tb, DEC, rm_, rids,
                                             lambda q_: FB.score_over([F_[q_] for F_ in FLK], Tb[rids[q_]], emp[rids[q_]], W_FB)[0],
                                             bool(tsw.MARK_COPIES and copies))
                    R["marked"] = mc_["marked"]
                    rep.setdefault("your marks on the made-up copies", []).append(dict(
                        mc_["n"], **{"decisions that come up more often (in a marked stretch)": int(mc_["marked"].sum())}))
                if MR.ROUGH_ON:                                   # 2026-12-18: the marker's guesses, weaker (unmarked missions)
                    rs_, nr_ = MR.score_rough(real, cands, Tb, DEC, {m["src"].split("@")[0] for m in real})
                    S += rs_[rids] * np.array([not m.get("aug") for m in moms], np.float32)[:, None]
                    rep.setdefault("guess marks", []).append(dict(nr_, weight=MR.W_ROUGH, moves_rewarded=int((rs_ > 0).sum()),
                                                                  moves_penalised=int((rs_ < 0).sum())))
            if NEND:                                              # 2026-12-18: every mission end, as synthetic marks (nn/mission_end.py)
                es_, ne_ = ME.score(real, cands, Tb, DEC, end_tab)
                S += es_[rids] * (np.array([not m.get("aug") for m in moms], np.float32) * rule_x)[:, None]
                rep.setdefault("mission ends (synthetic marks)", []).append(dict(ne_, weight=ME.W_END, moves_rewarded=int((es_ > 0).sum()),
                                                                                 moves_penalised=int((es_ < 0).sum())))
            if want_go:                                           # what can justify a move at each decision (teacher_target.justified)
                na_ = np.array([not m.get("aug") for m in moms], bool)
                rc_ = TG.reach_of(rids, na_, ms_, rs_, es_, None if mc_ is None else mc_["copies"])
                J_, jp_ = TG.justified_over(FLK, Tb, rids, {"mark": rc_["mark"], "guess": rc_["guess"], "end": rc_["end"],
                                                       "moment_back": TG.moment_back(moms), "silent": TG.silent_now(moms, DEC)})
                R.update(Pr=S - S0_, S0=S0_, J=J_, jparts=jp_, leave=rc_["leave"], rule_x=rule_x, real_rows=na_)
        R.update(cands=cands, joins=joins, S=S, best=S.argmax(1), tgt=torch.softmax(torch.tensor(S, device="cuda") * TGT_T, 1),
                 Lm=Lm)
        if tsw.GO:                                                # C1: move now? (yes / no, by the rules) + which move (over the moves)
            two_ = TG.two_part(S, R["Pr"], R["emp"][rids], R["J"], R["leave"], TGT_T, tsw.GO_MARGIN, tsw.RULE_MASK, "cuda")
            R.update(tgt=two_["tgt"], best=two_["best"], best_move=two_["best_move"], ygo=two_["ygo"], nomove=two_["nomove"],
                     has_move=two_["has_move"], rules_move=two_["rules_move"])
            rep.setdefault("move-now target (real decisions)", []).append(dict(
                TG.go_report(R["jparts"], R["J"], R["ygo"], R["rules_move"], R["leave"], np.flatnonzero(R["real_rows"])),
                **{"moves the rules rank below staying (share of all moves)": two_["moves the rules rank below staying (share of all moves)"],
                   "which move: only over moves the rules do not rank below staying": bool(tsw.RULE_MASK)}))
        if DJ_STEMS:                                              # how often the teachers' pick is a DJ stem move
            isdj = np.array([[c[0].startswith("dj: ") for c in cs] for cs in cands])
            rep.setdefault("teachers' favourite: DJ stem moves (share)", []).append(
                round(float(isdj[rids, R["best"]].mean()), 3))

    def build_j(ix, for_judge=False):                         # the judge's inputs (no event map); for_judge: the judge's own move description
        r_ = rid[ix]
        rc = r_.cpu()
        acj = R["Ac"][rc].cuda(non_blocking=True).float()
        return torch.cat([Gm[ix][:, None].expand(-1, A, -1, -1), J2.judge_action(acj) if for_judge else acj,
                          R["Hh"][rc].cuda(non_blocking=True).float()], -1), R["Mk"][r_], R["E"][r_]

    Fo = torch.from_numpy(Fo_known if Fo_known is not None else FS.for_moments(
        fore_ck, miss, moms, every_s, t_of=(lambda m: m.get("tg")) if ROUNDS else None)).cuda() if NFC else None
    if NFC:
        rep["moments with a forecast (share)"] = round(float((Fo.abs().sum((1, 2)) > 0).float().mean()), 3)

    def build(ix):                                            # the conductor net's inputs (+ the song event map, the forecast)
        X, m, e = build_j(ix)
        if NEV:
            X = torch.cat([X, R["Ev"][rid[ix].cpu()].cuda(non_blocking=True).float() / 255.0], -1)
        if NFC:
            X = torch.cat([X, Fo[ix][:, None].expand(-1, A, -1, -1).float()], -1)
        if NEND:
            X = torch.cat([X, Ed[ix][:, None].expand(-1, A, -1, -1).float()], -1)
        if NS:
            X = torch.cat([X, Sd[rid[ix]][:, None].expand(-1, A, -1, -1).float()], -1)
        if NAIR:
            X = torch.cat([X, Ad[rid[ix]][:, None].expand(-1, A, -1, -1).float()], -1)
        return X, m, e

    def build0(ix):                                           # build(ix) for the keep row alone, (n, 1, ...): the move-now batch
        r_ = rid[ix]                                          # (CONDUCTOR_TGT_GO; checked against build() before training)
        rc = r_.cpu()
        X = torch.cat([Gm[ix][:, None], R["Ac"][rc, :1].cuda(non_blocking=True).float(), R["Hh"][rc, :1].cuda(non_blocking=True).float()], -1)
        if NEV:
            X = torch.cat([X, R["Ev"][rc, :1].cuda(non_blocking=True).float() / 255.0], -1)
        if NFC:
            X = torch.cat([X, Fo[ix][:, None].float()], -1)
        if NEND:
            X = torch.cat([X, Ed[ix][:, None].float()], -1)
        if NS:
            X = torch.cat([X, Sd[r_][:, None].float()], -1)
        if NAIR:
            X = torch.cat([X, Ad[r_][:, None].float()], -1)
        return X, R["Mk"][r_], R["E"][r_][:, :1]

    make_round(0)
    joins = R["joins"]
    share = lambda picks: {j: round(float((joins[picks] == j).mean()), 3) for j in ("keep", "stem remix") + tuple(n for n, _ in JUMPS) + IN_LABELS + JOINS}
    rep["teachers' favourite move (share)"] = share(R["best"])
    if MB.ON:                                                 # is one blend the answer to everything?
        bm_, cnt_ = R.get("best_move", R["best"]), {}
        for i_ in np.flatnonzero(np.array([not m_.get("aug") for m_ in moms], bool)):
            c_ = R["cands"][rids[i_]][int(bm_[i_])]
            s_ = MB.style_of(c_)
            if s_ is not None and not ("has_move" in R and not bool(R["has_move"][i_])):
                k_ = ("song: " if c_[6] in SONG_CHANGE else "in-song: ") + s_.split("_")[0]
                cnt_[k_] = cnt_.get(k_, 0) + 1
        n_ = max(1, sum(cnt_.values()))
        rep["teachers' favourite blend (share of the joins they pick)"] = {k_: round(v_ / n_, 3) for k_, v_ in sorted(cnt_.items(), key=lambda x: -x[1])[:16]}
        print("teachers' favourite blends:", rep["teachers' favourite blend (share of the joins they pick)"], flush=True)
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
    mu = torch.cat([gmu, rmu, torch.zeros(NEV + NFC + NEND + NS + NAIR, device="cuda")])     # (mission-end, state, airlock inputs: 0..1, raw too)
    sd = torch.cat([gsd, rsd, torch.ones(NEV + NFC + NEND + NS + NAIR, device="cuda")])
    srcs = sorted({m["src"].split("@")[0] for m in real})
    random.Random(3).shuffle(srcs)
    cnt = {r: sum(m["src"].split("@")[0] == r for m in real) for r in srcs}
    hold, acc = set(), 0
    for r in srcs:
        if len(srcs) > 1 and acc < 0.2 * len(real) and acc + cnt[r] < 0.4 * len(real):
            hold.add(r)
            acc += cnt[r]
    hf = os.path.join(HERE, "cache", "nn", "holdout.json")          # 2026-12-13: the unseen missions stay unseen from run to run
    if os.path.exists(hf):                                          # (a run may start from an earlier net); 1 in 4 new ones joins them
        hd = json.load(open(hf))
        new_ = [r for r in srcs if r not in hd["known"]]
        hd["hold"] += sorted(new_)[::4]
        hd["known"] += new_
        hold = set(hd["hold"]) & set(srcs)
        if n_rec is None and not teacher_only and not ROUNDS:     # (a round never moves a mission in or out)
            json.dump(hd, open(hf, "w"), indent=1)
    rep["unseen missions"] = sorted(hold)
    seen_ = lambda m: False
    if os.environ.get("CONDUCTOR_MARKS", "0") == "1":             # a marked stretch trains, wherever its mission sits; the
        from . import mark_reward as MR                           # last share of its marks stays unseen (nn/mark_check.py)
        tu_ = MR.trained_until(MR.by_recording(set(srcs)))
        seen_ = lambda m: any(a <= float(m.get("tg", -1e9)) < b for a, b in tu_.get(m["src"].split("@")[0], ()))
        rep["marked stretches that train"] = {r: [(round(a), round(b)) for a, b in v] for r, v in tu_.items()}
    if NEND:                                                      # 2026-12-18: a mission end trains wherever its mission sits;
        seen0_ = seen_                                            # 1 in ME.UNSEEN_EVERY stays out of training (mission_end check)
        seen_ = lambda m: seen0_(m) or ("end_e" in m and not m["end_e"]["unseen"])
        end_out_ = lambda m: "end_e" in m and m["end_e"]["unseen"]
    else:
        end_out_ = lambda m: False
    va = [i for i, m in enumerate(moms) if m["src"].split("@")[0] in hold and not m.get("aug") and not seen_(m)]
    tr = [i for i, m in enumerate(moms) if (m["src"].split("@")[0] not in hold or seen_(m)) and not end_out_(m)]
    if not va:
        ids = [i for i, m in enumerate(moms) if not m.get("aug")]
        random.Random(3).shuffle(ids)
        vr = {moms[i]["rid"] for i in ids[: len(ids) // 10]}
        va = [i for i in ids if moms[i]["rid"] in vr]
        tr = [i for i, m in enumerate(moms) if m["rid"] not in vr]
    if tsw.MARK_SPLIT:                                            # the unseen share of every marked stretch never trains, in any
        from . import mark_reward as MR                           # mission, copies included (it trained in the missions that train)
        out_ = TG.split_mask(MR, moms, MR.by_recording(set(srcs)))
        gone_ = [i for i in tr if out_[i]]
        tr = [i for i in tr if not out_[i]]
        rep["the marks' unseen share kept out of training"] = {
            "decisions taken out of training": len(gone_), "of them real ones": int(sum(not moms[i].get("aug") for i in gone_)),
            "real decisions in that share, all missions": int(sum(not moms[i].get("aug") for i in np.flatnonzero(out_)))}
    rep["training moments"], rep["unseen-mission moments"] = len(tr), len(va)
    tr_t, va_t = torch.tensor(tr, device="cuda", dtype=torch.long), torch.tensor(va, device="cuda", dtype=torch.long)
    if tsw.PREFLIGHT or teacher_only:                             # A5 / C3: the teachers sit the exam on the unseen missions first
        MR_ = None
        if os.environ.get("CONDUCTOR_MARKS", "0") == "1":
            from . import mark_reward as MR_
        nm_ = {m["src"].split("@")[0] for m in real}
        sp_, spl_ = TG.silence_spans(MR_, MR_.by_recording(nm_) if MR_ else None, end_tab,
                                     TG.guess_silences(MR_, nm_) if MR_ and (MR_.ROUGH_PLACES or tsw.SIL_GUESS) else None)
        # (a one-softmax teacher has no move-now target of its own: "it says move" is then "its pick is not keep")
        pf_ = TG.preflight_exam(FLK, R["Tb"], R["emp"], rids, va, moms, R["cands"], R["best"], ygo=R["ygo"] if tsw.GO else R["best"] != 0,
                                major=R["jparts"]["_major"], miss=miss, every_s=every_s, dec=DEC, spans=sp_, spans_literal=spl_,
                                device="cuda")
        if FB.P24:                                            # 2026-12-20 pass 24: the teachers on the new points, unseen missions
            va_n_ = np.array(va, int)
            ex24_ = FB.exam([F_[va_n_] for F_ in FLK], R["Tb"][rids[va_n_]], R["emp"][rids[va_n_]], TG._np(R["best"]).astype(int)[va_n_])
            keep_ = [n_ for n_ in ex24_ if n_ in FB.P24_POINTS]
            rep["teacher exam: pass 24 points"] = {n_: ex24_[n_] for n_ in keep_}
            for n_ in keep_:
                print(f"teacher | pass 24 | {n_}: {ex24_[n_]}", flush=True)
            mx_ = float(os.environ.get("CONDUCTOR_AHEAD_TEACHER_MAX", "0") or 0)
            if FB.AHEAD and mx_ > 0:                          # the net can't learn what the teachers don't do
                bad24_ = [(n_, ex24_[n_]["wrong when it could"]) for n_ in FB.AHEAD_POINTS
                          if n_ in ex24_ and ex24_[n_]["wrong when it could"] is not None and ex24_[n_]["wrong when it could"] > mx_]
                if bad24_:
                    pf_["passes"] = False
                    pf_["failed"] = list(pf_["failed"]) + [f"pass 24: the teachers lose on '{n_}' {w_:.0%} of the time a winning "
                                                           f"move is on offer (max {mx_:.0%})" for n_, w_ in bad24_]
                    pf_["lines"] = list(pf_["lines"]) + ["PASS 24 TEACHER CHECK FAILED: " + x_ for x_ in pf_["failed"][-len(bad24_):]]
        if FB.LOOP:                                           # 2026-12-21 pass 25: hub and missions apart; the limit stops the run
            rep["teacher exam: pass 25 points"], bad25_ = FB.loop_exam(
                [F_[va_n_] for F_ in FLK], R["Tb"][rids[va_n_]], R["emp"][rids[va_n_]], TG._np(R["best"]).astype(int)[va_n_],
                float(os.environ.get("CONDUCTOR_FB_LOOP_TEACHER_MAX", "0") or 0))
            for where_, rows_ in rep["teacher exam: pass 25 points"].items():
                for n_, e_ in rows_.items():
                    print(f"teacher | pass 25 | {where_} | {n_}: {e_}", flush=True)
            if bad25_:
                pf_["passes"] = False
                pf_["failed"], pf_["lines"] = list(pf_["failed"]) + bad25_, list(pf_["lines"]) + ["PASS 25 TEACHER CHECK FAILED: " + x_ for x_ in bad25_]
        for ln_ in pf_["lines"]:
            print("teacher | " + ln_, flush=True)
        rep["teacher exam"], rep["teacher exam: passes"], rep["teacher exam: failed pass marks"] = pf_["exam"], pf_["passes"], pf_["failed"]
        rep["teacher exam: decisions (unseen missions, real)"] = pf_["decisions"]
        rep["teacher exam: pass marks"] = [f"{n_} | {f_} {o_} {l_:g}" for n_, f_, o_, l_ in TG.PASS_MARKS]
        if teacher_only:                                          # the parts of the teachers' score, for teacher_target.tune
            tp_ = os.path.join(os.path.dirname(REPORT), f"teacher_parts_{R['terms']['rkey']}.pt")
            torch.save(TG.tuner_parts(FLK if KN.ON else FLG, R["Tb"], R["emp"], rids, va, moms, R["terms"], R["S0"], R["Pr"], R["rule_x"], R["J"],
                                      R["leave"], R["jparts"]["_major"],
                                      {"W_FB": W_FB, "W_JUDGE": tsw.W_JUDGE if tsw.SHRINK else 1.0, "W_LEVEL": w_level, "W_SEAM": w_seam,
                                       "W_REACT": R["terms"]["w_react"], "GO_MARGIN": tsw.GO_MARGIN},
                                      go=tsw.GO, rule_mask=tsw.RULE_MASK, shrink=tsw.SHRINK, miss=miss, cands=R["cands"],
                                      every_s=every_s, dec=DEC, spans=sp_, spans_literal=spl_, device="cuda"), tp_ + ".tmp")
            os.replace(tp_ + ".tmp", tp_)
            rep["teacher exam: parts for the tuner"] = tp_
        rep["total s"] = round(time.time() - t_start, 1)
        with open(REPORT.replace(".json", sfx + "_teacher.json"), "w", encoding="utf-8") as fh_:
            json.dump(rep, fh_, indent=1)
        if teacher_only or not pf_["passes"]:
            print("the teachers pass their exam" if pf_["passes"] else
                  f"the teachers FAIL {len(pf_['failed'])} pass mark(s): no net is trained on them", flush=True)
            dash.done()
            R.clear()
            del Gm, judges, DJ
            release(G)
            if teacher_only:
                return rep
            raise SystemExit(TG.EXIT_TEACHER)
    Dx, Dm = D["x"].cuda(), D["mask"].cuda()
    De = pad_e(torch.tensor(_rated_match(D)).cuda(), NE)
    rep["rated options with known song match"] = int((De[:, 4] > 0).sum())
    pairs = torch.tensor([(a, b) for mo, ids in by.items() if mo not in gate for a in ids for b in ids if y[a] > y[b] + 0.3],
                         device="cuda")
    rep["rated anchor pairs"] = int(len(pairs))
    rep["transition anchor pairs (quad/pair training half)"] = int(len(q_tr))
    Qm = torch.zeros(len(Qx), TMAX, dtype=torch.bool, device="cuda")
    Qm[:, :TT.T_LIVE] = True
    cnet = conductor_net(FC, drop=drop, go_e=tsw.GO).cuda()
    LR, init = 6e-4, os.environ.get("CONDUCTOR_INIT")
    if init:                                                  # 2026-12-13: go on from a trained net; what it has no weights for starts at 0
        ck0 = torch.load(init, map_location="cuda", weights_only=False)
        # 2026-12-18 / 2026-12-19: a net from before the mission-end, state or airlock inputs gets them with zero weights:
        # it starts out exactly as it was (widen_inputs; anything else that does not fit stops the run)
        st0, w0 = ck0["state"], ck0["state"]["song.0.weight"]
        if tsw.GO:                                            # a net from before the two-part target: the second move-now head
            new_go_ = [k_ for k_ in cnet.state_dict() if k_.startswith("move2.") and k_ not in st0]   # starts at zero
            st0 = dict(st0, **{k_: cnet.state_dict()[k_].detach().clone() for k_ in new_go_})
            if new_go_:
                rep["move-now head that reads the move's song inputs"] = f"new on {os.path.basename(init)} (starts at zero)"
        elif any(k_.startswith("move2.") for k_ in st0):
            raise SystemExit("CONDUCTOR_INIT: that net was trained with CONDUCTOR_TGT_GO=1 (it has the second move-now head); "
                             "set CONDUCTOR_TGT_GO=1 to go on from it")
        if w0.shape[1] < NE:
            st0 = dict(st0, **{"song.0.weight": torch.nn.functional.pad(w0, (0, NE - w0.shape[1]))})
        st0, mu0, sd0, new0 = widen_inputs(st0, ck0["mu"].cuda(), ck0["sd"].cuda(), int(ck0["F"]), FC,
                                           {"end": ck0.get("end"), "nst": ck0.get("nst"), "air": ck0.get("air")},
                                           {"end": NEND, "nst": NS, "air": NAIR})
        if new0:
            rep["mission-end inputs" if new0 == ["end"] else "new inputs (mission end / state / airlock)"] = \
                f"new: {FC - ck0['F']} zero-weight columns on {os.path.basename(init)}"
        cnet.load_state_dict(st0)
        mu, sd, LR = mu0, sd0, 4e-4
        rep["started from"] = os.path.basename(init)
    from . import learn as LN                                 # 2026-12-26: how it learns (CONDUCTOR_STEP_LEARN; off = as it was)
    ema, l1_ = None, LN.ONE
    if l1_:
        LR, wd, steps = l1_["lr"] or LR, wd if l1_["wd"] is None else l1_["wd"], l1_["steps"] or steps
        if l1_["cap"] or l1_["fresh"]:
            raise SystemExit("CONDUCTOR_STEP_LEARN: cap and fresh are for the bake-off only")
        if l1_["drop"] is not None:
            LN.set_drop(cnet, l1_["drop"])
        ema = LN.Ema(cnet, l1_["ema"]) if l1_["ema"] else None
        rep["how it learns"] = {k_: v_ for k_, v_ in l1_.items() if v_ is not None}
    opt = torch.optim.AdamW(cnet.parameters(), lr=LR, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.1)
    stake = None
    if GRF.FREE and not tsw.STAKE_FIX:                        # moments one of the user's points is about come up more often
        hit_n = np.zeros((len(FLK), len(moms)), bool)           # (nn/known.py: in at least half of the likely futures)
        for i_, (nm_, _, fn_, w_, l_) in enumerate(FB.active_points()):   # = FB.POINTS unless CONDUCTOR_GOALS_1219=1
            if nm_.startswith(("horde", "boss", "a fight", "never", "a lull", "the music", "a song near", "a major", "a medium", "a minor", "a calm", "a fight doesn't", "no layer on top", "a fight gets a fast", "a cleared crowd", "no stem cut", "the right piece", "a long calm", "a larger change", "deep in a horde",
                               "a first horde", "a crowd +/-8", "a boss may", "a late move", "the hub is")):   # (the loop points: "a calm", "a fight")
                for k0 in range(0, len(moms), 8192):
                    q_ = rids[k0:k0 + 8192]
                    for d_, F_ in enumerate(FLK):
                        wh_, wi_, _ = fn_(FB._V(F_[k0:k0 + 8192], R["Tb"][q_]))
                        hit_n[d_, k0:k0 + 8192] |= (wh_ & (np.asarray(wi_) >= 0.5) & ~R["emp"][q_]).any(1)
        hit_ = hit_n.mean(0) >= 0.5
        rep["moments where one of your points has a winning move (share)"] = round(float(hit_.mean()), 3)
        stake = torch.tensor(np.where(hit_, float(os.environ.get("CONDUCTOR_STAKE", "2.5")), 1.0), dtype=torch.float32, device="cuda")[tr_t]
        if float(hit_.mean()) > 0.999:                        # (A4: said out loud; CONDUCTOR_STAKE_FIX=1 drops it)
            rep["the stake weighs every moment alike: it changes nothing"] = True
    if R.get("marked") is not None and R["marked"].any():     # 2026-12-19 (CONDUCTOR_GOALS_1219): the marked stretches come up
        from . import mark_reward as MR                       # ~OVERSAMPLE times as often (1,473 of 77,615 decisions before)
        ov_ = torch.tensor(MR.oversample(R["marked"]), dtype=torch.float32, device="cuda")[tr_t]
        if tsw.MARK_X is not None:                            # (CONDUCTOR_TGT_MARK_X: its own factor)
            ov_ = torch.tensor(np.where(R["marked"], tsw.MARK_X, 1.0), dtype=torch.float32, device="cuda")[tr_t]
        stake = ov_ if stake is None else stake * ov_
        rep["marked-stretch decisions oversampled"] = {"x": MR.OVERSAMPLE, "training decisions": int((ov_ > 1).sum())}
        if tsw.MARK_X is not None:
            rep["marked-stretch decisions oversampled"] = {"x": tsw.MARK_X, "training decisions": int((ov_ != 1).sum())}
    W_MOM = float(os.environ.get("CONDUCTOR_W_MOMENTS", "1") or 1)   # pass 23: major / medium game moments are < 5 % of decisions
    if W_MOM != 1.0:                                          # and were swamped: they are drawn W_MOM times as often (both the main
        from . import tiers as TI_m                           # batch and the move-now batch draw by `stake`); off = unchanged
        mm_ = np.array([(lambda x: x is not None and x[2] in ("major", "medium"))(TI_m.now_moment(m_.get("mo"))) for m_ in moms], bool)
        mw_ = torch.tensor(np.where(mm_, W_MOM, 1.0), dtype=torch.float32, device="cuda")[tr_t]
        stake = mw_ if stake is None else stake * mw_
        rep["major/medium moment decisions drawn more often"] = {"x": W_MOM, "training decisions": int((mw_ != 1).sum()),
                                                                 "of": int(len(tr_t))}
    W_HIT = float(os.environ.get("CONDUCTOR_HIT_WEIGHT", "1") or 1)   # 2026-12-21: a moment is fresh and the last hit was < 8 s ago:
    if W_HIT != 1.0:                                          # its teachers say no almost always, the net hit again (half of all hits
        from . import tiers as TI_h                           # in three real missions): drawn W_HIT times as often
        hm_ = np.array([(FB.held(m_) if FB.ONE else float(m_.get("since_accent", 1e9)) < FB.PILE_S) and TI_h.now_moment(m_.get("mo")) is not None for m_ in moms], bool)
        hw_ = torch.tensor(np.where(hm_, W_HIT, 1.0), dtype=torch.float32, device="cuda")[tr_t]
        stake = hw_ if stake is None else stake * hw_
        rep["just hit, a moment fresh: decisions drawn more often"] = {"x": W_HIT, "training decisions": int((hw_ != 1).sum()), "of": int(len(tr_t))}
    W_AH = float(os.environ.get("CONDUCTOR_AHEAD_WEIGHT", "1") or 1)   # 2026-12-20 pass 24: the song about to run into (or just
    if W_AH != 1.0 and GRF.FREE and FB.P24:                   # ran into) a part that doesn't fit: drawn W_AH times as often
        def am_of(F_):
            fa_ = F_[:, F_.shape[1] - len(FB.FLAGS_A):]
            return (fa_[:, 0] <= FB.HOT_S) | (fa_[:, 2] > 0.5) if not FB.LOOP else FB.loop_wanted(FB.loop_part(F_), fa_)
        am_ = np.mean([am_of(F_) for F_ in FLK], 0) >= 0.5
        kx_ = np.array([float(m_.get("ahead_kept_x", 1.0) or 1.0) for m_ in moms], np.float32)   # already kept kx_ x as
        aw_ = torch.tensor(np.where(am_, np.maximum(1.0, W_AH / kx_), 1.0), dtype=torch.float32, device="cuda")[tr_t]   # readily
        stake = aw_ if stake is None else stake * aw_
        if FB.LOOP:                                           # 2026-12-21 pass 25: "a part change ahead" comes up as often with the
            near_ = torch.tensor(np.array([FB.loop_fits_near(m_) for m_ in moms], bool) & ~np.asarray(am_, bool), device="cuda")[tr_t]   # crowd it
            want_ = torch.tensor(np.asarray(am_, bool), device="cuda")[tr_t]                   # fits as with one it doesn't: the net sees
            up_ = float((stake[want_].sum() / stake[near_].sum().clamp(min=1e-6)).clamp(1.0, 16.0)) if bool(near_.any()) else 1.0   # the same song
            stake = torch.where(near_, stake * up_, stake)
            rep["part change ahead: a misfit / one that fits (decisions, share of the draws)"] = \
                [[int(want_.sum()), int(near_.sum())], [round(float(stake[w_].sum() / stake.sum()), 3) for w_ in (want_, near_)], round(up_, 2)]
        rep["ahead / ran-into decisions drawn more often"] = {"x": W_AH, "x after the thinning's": round(float(aw_[aw_ != 1].mean()), 3) if bool((aw_ != 1).any()) else 1.0,
                                                              "training decisions": int((aw_ != 1).sum()),
                                                              "of": int(len(tr_t))}
    if ROUNDS:                                                # plan D4: half of each batch from the newest round (by weight)
        old_ =torch.tensor([int(moms[i].get("round", ROUND_K)) < ROUND_K for i in tr], dtype=torch.bool, device="cuda")
        if bool(old_.any()) and bool((~old_).any()):
            stake = half_weights(stake if stake is not None else torch.ones(len(tr_t), device="cuda"), old_)
            rep["batch share from the newest round"] = 0.5
    nb =max(1, min(32 * 69 // A * int(os.environ.get("CONDUCTOR_NB_MULT", "4")), len(tr)))   # 2026-12-11: x4, the store is off the card
    rep["batch"] = {"decisions a step": nb, "moves each": A, "rated pairs a step": 128 if len(pairs) else 0,
                    "transition pairs a step": 128 if len(q_tr) else 0, "move-now decisions a step (keep row only)": tsw.NB_GO if tsw.GO else 0,
                    "drawn by": "stake / marked stretches" if stake is not None else "all alike"}
    if tsw.GO and tsw.NB_GO:                                  # the keep-row batch must be build()'s first row, bit for bit
        ix_ = tr_t[:6]
        a_, b_ = build(ix_), build0(ix_)
        if not (torch.equal(a_[0][:, :1], b_[0]) and torch.equal(a_[1], b_[1]) and torch.equal(a_[2][:, :1], b_[2])):
            raise RuntimeError("build0 is not build()'s keep row: an input group was added to one and not the other")
        del a_, b_
    # live, the app only knows the game up to the decision: the net never sees the game after it (the teachers do)
    from .decisions import TICK
    past = torch.ones(TMAX, FC, device="cuda")
    past[int(DEC / TICK) + 1:, :NG] = 0.0
    if NFC:
        past[int(DEC / TICK) + 1:, O_FC:O_FC + NFC] = 0.0
    if NEND:                                                  # the mission-end inputs: past only, as the game
        past[int(DEC / TICK) + 1:, O_END:O_END + NEND] = 0.0
    if NS:                                                    # the state: what is scheduled runs on (columns 0-6), the rest is past only
        past[int(DEC / TICK) + 1:, [O_ST + c_ for c_ in SI.PAST_ONLY]] = 0.0
    if NAIR:                                                  # the airlock inputs: past only, as the game
        past[int(DEC / TICK) + 1:, O_AIR:O_AIR + NAIR] = 0.0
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
        # 2026-12-15 user: "it seems to be doing a lot of like filtering and processing in game, which is really low quality
        # and makes the music sound like shit". That was this teacher: with nobody near, drums 0.75 / bass 0.85 / top 0.6 -
        # the song rebuilt from separated stems, muffled, 37 % of a mission. The full song is the sound; calm vs intense
        # comes from the song's own parts. Stem moves stay as the net's DJ moves on moments.
        if os.environ.get("CONDUCTOR_STEMS_FULL", "1") == "1":
            STG = torch.ones_like(STG)
        rep["stem teacher (drums, bass, top) mean"] = [round(float(v), 3) for v in STG.mean(0)]
        STW = torch.tensor([3.0 if boss_now(m) else 1.0 for m in moms], device="cuda")

    # 2026-12-13: learning fits whatever memory is free. A batch goes through in pieces (same gradient), and running out
    # halves the piece instead of killing the run.
    micro = {"train": nb, "score": 48}

    def fit_mem(kind, fn):
        while True:
            try:
                return fn()
            except torch.OutOfMemoryError:
                if micro[kind] <= 1:
                    raise
                recap()
                micro[kind] = max(1, micro[kind] // 2)
            print(f"out of GPU memory ({kind}): pieces of {micro[kind]} moments from here", flush=True)
            torch.cuda.empty_cache()

    def scores(ix):
        return fit_mem("score", lambda: _scores(ix))

    def _scores(ix):
        out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for k in range(0, len(ix), micro["score"]):
                vb = ix[k:k + micro["score"]]
                Xv, mv_, ev = build(vb)
                mv_ = mv_.repeat_interleave(A, 0)
                sc, ml = cnet(norm(Xv.reshape(len(vb) * A, TMAX, -1), mv_), mv_, ev.reshape(len(vb) * A, -1), both=True)
                out.append((sc.float().view(len(vb), A), ml.float().view(len(vb), A)[:, 0]))
        return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])

    best_vl, best_state, best_step = 1e9, None, 0
    ho_ = None                                                # (the held-out KL of the latest check; report only)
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
    # 2026-12-21 user: a run that dies goes on where it was. Every check writes the whole state of the learning; a new start
    # of the same round takes it up again if the net, the data and what the teachers want are still the same (a fix that
    # changes the teachers' picks starts the steps afresh: half-learned old targets are no start). CONDUCTOR_CKPT=0: off.
    CK = os.path.join(ROUND_DIR, "train_ckpt.pt") if ROUND_DIR and rounds == 1 and os.environ.get("CONDUCTOR_CKPT", "1") == "1" else None
    ck_fp = {"steps": steps, "batch": nb, "moves": A, "inputs": FC, "moments": len(moms), "training": len(tr), "lr": LR,
             "from": os.environ.get("CONDUCTOR_INIT", ""), "songs": SONG_SEED, **({"how": repr(l1_)} if l1_ else {}),
             **({"known": hashlib.sha1(np.stack(FLK).tobytes()).hexdigest()[:16]} if KN.ON else {})}
    CK_REP = ("held-out KL per head, each check", "fit check, each check", "levelled off at step")

    def ck_save(next_step):
        try:
            torch.save({"fp": ck_fp, "picks": np.asarray(R["best"]), "step": next_step, "net": cnet.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "rng": (torch.get_rng_state(), torch.cuda.get_rng_state()), "mu": mu, "sd": sd,
                        "best": (best_vl, best_state, best_step), "plat": dict(plat), "last": (vl, agree, ho_), "ema": (ema.avg, ema.n) if ema else None,
                        "rep": {k: rep[k] for k in CK_REP if k in rep}}, CK + ".tmp")
            os.replace(CK + ".tmp", CK)
        except Exception as ex_:                              # a full disk must not cost the training
            print(f"checkpoint not saved: {ex_!r}", flush=True)

    def ck_load():
        """The saved state if it belongs to this training, else None (and why)."""
        if CK is None or not os.path.exists(CK):
            return None
        try:
            c = torch.load(CK, map_location="cpu", weights_only=False)      # (each part goes back to its own place)
            diff = [k for k in ck_fp if c["fp"].get(k) != ck_fp[k]]
            same = float(np.mean(c["picks"] == np.asarray(R["best"]))) if not diff else 0.0
        except Exception as ex_:
            print(f"checkpoint not usable: {ex_!r}", flush=True)
            return None
        if diff or same < 0.98:
            print("checkpoint not used, the steps start afresh: " + (f"different {diff}" if diff else
                  f"the teachers now pick another move at {100 * (1 - same):.1f} % of the moments"), flush=True)
            return None
        return c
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
        if tsw.GO:                                            # C1: two batches a step. Which move: the decisions that move come
            ygo_t = torch.tensor(R["ygo"], dtype=torch.float32, device="cuda")   # up more (the ones that stay: at GO_FLOOR);
            nomove_t = R["nomove"]                            # move now: every decision alike, the keep row only
            ov_go = stake if stake is not None else torch.ones(len(tr_t), device="cuda")
            pw_ = TG.which_weights(ov_go, ygo_t[tr_t], R["has_move"][tr_t], tsw.GO_FLOOR)
            R["p_which"], R["p_go"] = pw_ / pw_.sum(), ov_go / ov_go.sum()      # (per training moment, in tr's order)
            rep.setdefault("which-move batch: decisions that say move (share drawn)", []).append(
                round(float((R["p_which"] * ygo_t[tr_t]).sum()), 3))
        fav = share(best)
        mxf = max(fav.values()) or 1
        dash.phase("Conductor net", total=steps, unit="steps",
                   detail=f"round {r + 1}/{rounds}: learns the teachers' verdict over every candidate move")
        dash.step(step)
        dash.stage(sub=f"round {r + 1}/{rounds}: {len(tr):,} training moments, {len(va):,} from missions it never sees; plus "
                       f"{len(pairs):,} rated pairs and {len(q_tr):,} transition pairs from you as anchors",
                   bars_title="what the teachers want this round (target)",
                   bars=[(j, v / mxf, f"{100 * v:.0f}%") for j, v in sorted(fav.items(), key=lambda kv: -kv[1])])
        def learn(opt, b, bg, pb, qb, seen_f, seen_g, noise=0.0):
            opt.zero_grad(set_to_none=True)
            tot = 0.0
            for k_ in range(0, nb, micro["train"]):
                bk = b[k_:k_ + micro["train"]]
                n_ = len(bk)
                Xb, mb, eb = build(bk)
                if NFC and (NS + NAIR or tsw.FORE_FIX):       # now and then no forecast: it must also play without one
                    Xb[..., O_FC:O_FC + NFC] *= seen_f[k_:k_ + n_, None, None, None]
                elif NFC:                                     # (as it was; with mission-end inputs this slice is not the forecast's)
                    Xb[..., -NFC:] *= seen_f[k_:k_ + n_, None, None, None]
                if noise:                                     # (the inputs' own spread; never the padding)
                    Xb = Xb + noise * sd * torch.randn_like(Xb) * (Xb != 0)
                m_ = mb.repeat_interleave(A, 0)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o_ = cnet(norm(Xb.reshape(n_ * A, TMAX, -1), m_), m_, eb.reshape(n_ * A, -1),
                              **({"stems": True} if w_stems else {"both": True}))
                    lo, ml = o_[0].float().view(n_, A), o_[1].float().view(n_, A)[:, 0]
                    l_ = -(tgt[bk] * torch.log_softmax(lo, 1)).sum(1).mean()
                    l_ = l_ + torch.nn.functional.binary_cross_entropy_with_logits(ml, mvt[bk])
                    if tsw.GO:                                # C1 (instead of the two lines above): which move, over the moves
                        l_ = TG.which_loss(lo, hid_["tgt"][bk], hid_["no"][bk]) if hid_["on"] else TG.which_loss(lo, tgt[bk], nomove_t[bk])
                        if bg is None:                        # move now on this batch's keep rows, weighted back to "all alike"
                            l_ = l_ + tsw.W_GO * TG.go_loss(ml, ygo_t[bk], 1.0 / (tsw.GO_FLOOR + (1.0 - tsw.GO_FLOOR) * ygo_t[bk]))
                    if w_stems:                               # gains for the music as it plays (the keep candidate)
                        # 2026-12-15: every candidate's gains, not only the keep one's - live, the gains after a blend
                        # come from the blend's row, which was never trained (pass 16: melody at 0.72-0.84 during a boss
                        # after a blend). Bosses weigh 3x (goals G8: the whole song at full volume)
                        se_ = (o_[2].float().view(n_, A, 3) - STG[bk][:, None]).pow(2).mean((1, 2))
                        if hid_["on"]:                        # (no hidden song in here either)
                            ke_ = (~hid_["c"][bk]).float()
                            se_ = ((o_[2].float().view(n_, A, 3) - STG[bk][:, None]).pow(2).mean(2) * ke_).sum(1) / ke_.sum(1).clamp_min(1)
                        l_ = l_ + w_stems * (se_ * STW[bk]).sum() / STW[bk].sum()
                (l_ * (n_ / nb)).backward()
                tot = tot + l_.detach() * (n_ / nb)
                del Xb, mb, eb, m_, o_, lo, ml, l_
            if tsw.GO and bg is not None:                     # C1: move now? - its own batch, the keep row of each decision
                Xg, kg, eg = build0(bg)
                if NFC:
                    Xg[..., O_FC:O_FC + NFC] *= seen_g[:, None, None, None]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    mlg = cnet(norm(Xg[:, 0], kg), kg, eg[:, 0], both=True)[1].float()
                    l_ = tsw.W_GO * TG.go_loss(mlg, ygo_t[bg])
                l_.backward()
                tot = tot + l_.detach()
                del Xg, kg, eg, mlg, l_
            for pr_, x_, k2, e_ in ((pb, Dx, Dm, De), (qb, Qx, Qm, Qe)):   # your ratings + your transition ratings
                if pr_ is None:
                    continue
                ia, ib = pr_[:, 0], pr_[:, 1]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    sa = cnet(norm(x_[ia], k2[ia]), k2[ia], e_[ia]).float()
                    sb = cnet(norm(x_[ib], k2[ib]), k2[ib], e_[ib]).float()
                    l_ = 0.5 * torch.nn.functional.softplus(sb - sa).mean()
                l_.backward()
                tot = tot + l_.detach()
            return tot

        hid_ = {"on": False}                                  # (the bake-off's hidden songs; off: nothing here changes)

        def draw(flat=1.0, hide=False):
            pf_ = pw_ if flat == 1.0 else pw_.clamp_min(0) ** flat * (pw_ > 0) if tsw.GO else None
            hid_["on"], og_ = bool(hide), ov_go if tsw.GO else None
            if hide:                                          # no practice on a decision with a hidden song playing, or whose
                pf_, og_ = pf_ * hid_["w"][tr_t], ov_go * hid_["g"][tr_t]                      # best moves go to one

            def one():
                b = tr_t[torch.randint(len(tr_t), (nb,), device="cuda") if stake is None else torch.multinomial(stake, nb, replacement=True)]
                bg = seen_g = None
                if tsw.GO:
                    b = tr_t[torch.multinomial(pf_, nb, replacement=True)]
                    bg = tr_t[torch.multinomial(og_, tsw.NB_GO, replacement=True)] if tsw.NB_GO else None
                    seen_g = (torch.rand(max(1, tsw.NB_GO), device="cuda") > 0.2).float()
                pb = pairs[torch.randint(len(pairs), (128,), device="cuda")] if len(pairs) else None
                qb = q_tr[torch.randint(len(q_tr), (128,), device="cuda")] if len(q_tr) else None
                if hide and LN.HIDE:                          # (your ratings do not say which songs they hold: left out)
                    pb = qb = None
                seen_f = (torch.rand(nb, device="cuda") > 0.2).float()
                return b, bg, pb, qb, seen_f, seen_g
            return one
        def by_mission():
            """Whole practice missions it never practises on (settings with hide=1), and decisions to check on."""
            import collections
            rec_ = np.array([m["src"].split("@")[0] for m in moms])
            hm_k = LN.hidden_missions(collections.Counter(rec_[tr].tolist()))
            if KN.ON:                                         # none whose future was lent to a decision that is practised
                hm_k = hm_k & KN.NO_LOAN
            hid_m, has_ = np.isin(rec_, sorted(hm_k)), tgt.sum(1) > 0
            open_ = (~torch.tensor(hid_m, device="cuda")).float()
            hid_.update(tgt=tgt, no=nomove_t, c=torch.zeros_like(nomove_t, dtype=torch.bool), w=open_ * has_.float(), g=open_)
            hs_ = has_.cpu().numpy()
            tm_ = lambda ix_: torch.tensor(sorted(random.Random(2).sample(ix_, min(1200, len(ix_)))), device="cuda", dtype=torch.long)
            sm_ = [i for i in tr if not moms[i].get("aug") and hs_[i]]
            out_ = {"practised missions": tm_([i for i in sm_ if not hid_m[i]]), "hidden missions": tm_([i for i in sm_ if hid_m[i]]),
                    "old recordings": tm_([i for i in va if hs_[i]])}
            print("own play | recordings in practice", len(set(rec_[tr].tolist())), "hidden", len(hm_k), "| practice decisions left",
                  int((open_[tr_t] > 0).sum()), "of", len(tr), "| checks", {k_: len(v_) for k_, v_ in out_.items()}, flush=True)
            return out_

        def on_cell(ix_):
            """How far from the teachers on these decisions: which move, move now, and what its picks lose against theirs."""
            l_, m_ = scores(ix_)
            h_ = TG.heldout(l_, m_, tgt[ix_], ygo_t[ix_], nomove_t[ix_], tsw.W_GO)
            n_ = ix_.cpu().numpy()
            g_ = R["ygo"][n_] > 0
            real_n = (S[n_] > -5e3) & (nomove_t[ix_].cpu().numpy() == 0)
            pk_ = TG.composite_pick(l_, torch.ones_like(m_), nomove_t[ix_])
            return [round(h_["which"], 3), round(h_["go"], 3), TG.regret(S[n_[g_]], pk_[g_], real_n[g_], "cuda").get("mean", 0.0)]

        # 2026-12-27: a real run picks its weights on practice missions it never practised (its own play, as in the game), no longer
        # on old recordings with another system's music: those stopped every run after 200-400 steps
        own_ = by_mission() if l1_ and l1_["hide"] and LN.HIDE_M and not LN.MANY else None
        if l1_ and l1_["hide"] and not own_ and not LN.MANY:
            raise SystemExit("CONDUCTOR_STEP_LEARN: hide=1 needs CONDUCTOR_STEP_HIDE_MISSIONS")
        one_batch = draw(l1_["flat"] if l1_ else 1.0, bool(own_))
        if LN.MANY:                                           # the bake-off: every setting from the same start, then the end
            if not tsw.GO:
                raise SystemExit("CONDUCTOR_STEP_BAKEOFF needs CONDUCTOR_TGT_GO=1")
            ms_ = sorted({moms[i]["src"].split("@")[0] for i in va}, key=lambda m_: -sum(moms[i]["src"].split("@")[0] == m_ for i in va))
            half_ = np.array([ms_.index(moms[i]["src"].split("@")[0]) % 4 in (1, 2) for i in va])      # whole missions, even sizes
            # every 3rd unseen decision (2026-12-26 user: "a lot of electricity to burn"): measuring all of them was much of the time
            vk_ = np.arange(0, len(va), max(1, len(va) // 2600))
            vn_, half_, vt_ = np.array(va)[vk_], half_[vk_], va_t[torch.tensor(vk_, device="cuda")]
            real_ = (S[vn_] > -5e3) & (nomove_t[vt_].cpu().numpy() == 0)
            tr_s = [i for i in tr if not moms[i].get("aug")]
            see_ = torch.tensor(random.Random(1).sample(tr_s, min(1000, len(tr_s))), device="cuda", dtype=torch.long)

            cells_ = {}
            if LN.HIDE:                                       # songs it never practises on (settings with hide=1)
                import collections
                al_ = {c[5] for r_ in cands for c in r_ if len(c) > 5 and c[5]} | {m["key"] for m in moms}
                hs_k = LN.hidden_songs(al_, _meta(), collections.Counter(moms[i]["key"] for i in tr))
                play_ = np.array([m["key"] in hs_k for m in moms])
                cr_ = np.zeros((int(max(rids)) + 1, A), bool)
                for r_ in range(len(cr_)):
                    for a_, c in enumerate(cands[r_][:A]):
                        cr_[r_, a_] = len(c) > 5 and bool(c[5]) and c[5] in hs_k
                hc_ = torch.tensor(cr_[np.asarray(rids)], device="cuda")
                t2_ = tgt * ~hc_
                kept_ = t2_.sum(1) / tgt.sum(1).clamp_min(1e-9)
                has_ = tgt.sum(1) > 0
                ok_, pl_ = kept_ >= 0.5, torch.tensor(play_, device="cuda")
                hid_.update(tgt=t2_ / t2_.sum(1, keepdim=True).clamp_min(1e-9), no=nomove_t | hc_, c=hc_,
                            w=(~pl_ & ok_ & has_).float(), g=(~pl_ & (ok_ | ~has_)).float())
                tm_ = lambda ix_: torch.tensor(sorted(random.Random(2).sample(ix_, min(900, len(ix_)))), device="cuda", dtype=torch.long)
                sm_ = [i for i in tr if not moms[i].get("aug")]
                full_ = lambda i: bool(use_[i])               # decisions that ask for a move, no hidden song among the best ones
                use_ = (has_ & ok_).cpu().numpy()
                cells_ = {"known mission, known song": tm_([i for i in sm_ if full_(i) and not play_[i]]),
                          "known mission, new song": tm_([i for i in sm_ if full_(i) and play_[i]]),
                          "new mission, known song": tm_([i for i in va if full_(i) and not play_[i]]),
                          "new mission, new song": tm_([i for i in va if full_(i) and play_[i]])}
                nm_ = lambda ks_: len({str((_meta().get(k_) or {}).get("title") or k_) for k_ in ks_})
                print("bakeoff | songs that play in practice", nm_({moms[i]["key"] for i in tr}), "of them hidden", nm_({moms[i]["key"] for i in tr if play_[i]}),
                      "| songs offered", nm_(al_), "hidden", nm_(hs_k), "| practice decisions left", int((hid_["g"][tr_t] > 0).sum()), "of", len(tr),
                      "| checks", {k_: len(v_) for k_, v_ in cells_.items()}, flush=True)

            if LN.HIDE_M:
                cells_ = by_mission()

            def in_cells():
                got_ = {}
                for k_, ix_ in cells_.items():
                    if LN.HIDE_M:
                        got_[k_] = on_cell(ix_)
                    elif len(ix_):                            # the same moves for all four: those that go to a known song
                        l_, m_ = scores(ix_)
                        h2_ = TG.heldout(l_, m_, hid_["tgt"][ix_], ygo_t[ix_], hid_["no"][ix_], tsw.W_GO)
                        got_[k_] = [round(h2_["which"], 3), round(h2_["go"], 3)]
                return got_

            def measure():
                if cells_:                                    # (the four cells are the whole check: minutes, not an hour)
                    c_ = in_cells()
                    if LN.HIDE_M:
                        h_ = c_["hidden missions"]
                        row_ = [h_[0] + tsw.W_GO * h_[1], *h_, c_["practised missions"][0], c_["old recordings"][2]]
                        return [row_, row_], ["hidden", "hidden which", "hidden go", "hidden regret", "practised which", "old recordings regret"], c_
                    n_ = c_.get("new mission, new song", [0.0, 0.0])
                    k_ = c_.get("new mission, known song", [0.0, 0.0])
                    row_ = [k_[0] + n_[0], k_[0], n_[0], k_[1]]
                    return [row_, row_], ["new missions", "known song", "new song", "go"], c_
                lv, ml = scores(vt_)
                pick = TG.composite_pick(lv, torch.ones_like(ml), nomove_t[vt_])
                hs = []
                for h_ in (False, True):
                    w_ = np.flatnonzero(half_ == h_)
                    wt_ = torch.tensor(w_, device="cuda")
                    k_ = TG.heldout(lv[wt_], ml[wt_], tgt[vt_][wt_], ygo_t[vt_][wt_], nomove_t[vt_][wt_], tsw.W_GO)
                    g_ = w_[R["ygo"][vn_[w_]] > 0]
                    hs.append([k_["total"], k_["which"], k_["go"], TG.regret(S[vn_[g_]], pick[g_], real_[g_], "cuda")["mean"]])
                ls, ms = scores(see_)
                kt_ = TG.heldout(ls, ms, tgt[see_], ygo_t[see_], nomove_t[see_], tsw.W_GO)
                return hs, ["total", "which", "go", "regret"], {"practised which": round(kt_["which"], 4), "practised go": round(kt_["go"], 4)}
            dr_ = conductor_net(FC, drop=drop, go_e=tsw.GO).cuda().state_dict()
            print(f"bakeoff | {len(LN.MANY)} settings | unseen decisions by half {[int((half_ == h_).sum()) for h_ in (False, True)]} | {len(tr)} to learn from", flush=True)
            LN.bake(cnet, {k: v.detach().clone() for k, v in cnet.state_dict().items()}, dr_, draw,
                    lambda o_, *b_: fit_mem("train", lambda: learn(o_, *b_)), measure, os.path.join(ROUND_DIR or os.path.dirname(REPORT), "bakeoff.json"),
                    LR, wd, steps, drop)
            dash.done()
            raise SystemExit(0)
        ck_ = ck_load() if r == 0 else None
        if ck_ is not None:
            cnet.load_state_dict(ck_["net"])
            opt.load_state_dict(ck_["opt"])
            sched.load_state_dict(ck_["sched"])
            mu.copy_(ck_["mu"])
            sd.copy_(ck_["sd"])
            step, (best_vl, best_state, best_step) = ck_["step"], ck_["best"]
            plat.update(ck_["plat"])
            if ema:
                ema.avg, ema.n = {k: v.cuda() for k, v in ck_["ema"][0].items()}, ck_["ema"][1]
            vl, agree, ho_ = ck_["last"]
            rep.update(ck_["rep"])
            torch.set_rng_state(ck_["rng"][0].cpu())
            torch.cuda.set_rng_state(ck_["rng"][1].cpu())
            rep["went on from the checkpoint at step"] = step
            print(f"going on from the checkpoint at step {step} of {steps}", flush=True)
            dash.step(step)
        del ck_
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
            bt_ = one_batch()
            loss = fit_mem("train", lambda: learn(opt, *bt_, l1_["noise"] if l1_ else 0.0))
            torch.nn.utils.clip_grad_norm_(cnet.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema:
                ema.update()
            if step % 10 == 0:
                pace()
            if step % 200 == 0 or step == steps - 1:
                cnet.eval()
                if ema:                                       # what is checked, shown and kept is the average
                    ema.__enter__()
                lv, mlv_ = scores(va_t)
                vl = float(-(tgt[va_t] * torch.log_softmax(lv, 1)).sum(1).mean())
                agree = float((lv.argmax(1).cpu().numpy() == best[va]).mean())
                # A4: how far each output is from its target on the unseen missions (KL: 0 = says what the teachers say; the
                # loss above also holds the target's own entropy, which no net can remove)
                ho_ = TG.heldout(lv, mlv_, tgt[va_t], ygo_t[va_t] if tsw.GO else mvt[va_t], nomove_t[va_t] if tsw.GO else None,
                                 tsw.W_GO if tsw.GO else 1.0)
                rep.setdefault("held-out KL per head, each check", []).append([step, round(ho_["which"], 4), round(ho_["go"], 4)])
                if tsw.EXAM and os.environ.get("CONDUCTOR_FIT_CURVE", "0") == "1" and (
                        step % int(os.environ.get("CONDUCTOR_FIT_CURVE_EVERY", "200")) == 0 or step == steps - 1):   # 2026-12-20 test: the fit check at every
                    fc_i, _ = TG.exam_rows(moms, va)                                   # check, on the rows the round is graded on
                    fc_s, fc_m = scores(torch.tensor(fc_i, device="cuda", dtype=torch.long))   # (report only; changes nothing)
                    fc_ = TG.net_vs_teacher([F_[fc_i] for F_ in FLK], R["Tb"][rids[fc_i]], R["emp"][rids[fc_i]],
                                            TG.net_pick(fc_s, fc_m, R["emp"][rids[fc_i]], tsw.GO), best[fc_i], device="cuda")
                    gaps_ = [round(abs(b_["net"] - b_["teachers"]), 3) for b_ in fc_["rows that do not fit"]]
                    rep.setdefault("fit check, each check", []).append(
                        {"step": step, "fits": fc_["fits"], "rows not fitting": len(gaps_), "worst gap": max(gaps_, default=0.0),
                         "gaps": {b_["row"] + " | " + b_["what"]: [b_["net"], b_["teachers"]] for b_ in fc_["rows that do not fit"]}})
                    print(f"fit curve | step {step} | rows not fitting {len(gaps_)} | worst gap {max(gaps_, default=0.0):.3f}", flush=True)
                    del fc_s, fc_m
                if tsw.GO:                                    # the two-part loss, and what it would play against what they play
                    vl = ho_["ce"]
                    agree = float((TG.composite_pick(lv, mlv_, nomove_t[va_t]) == best[va]).mean())
                if tsw.KL_STOP:                               # levelling off and the best weights are read on the KL
                    vl = ho_["total"]
                if own_:
                    oc_ = {k_: on_cell(ix_) for k_, ix_ in own_.items()}
                    vl = oc_["hidden missions"][0] + tsw.W_GO * oc_["hidden missions"][1]
                    rep.setdefault("own play, each check: [which, go, regret]", []).append({"step": step, **oc_})
                    print(f"own play | step {step} | {oc_}", flush=True)
                if vl < best_vl:
                    best_vl, best_step = vl, step
                    best_state = {k: v.detach().clone() for k, v in cnet.state_dict().items()}
                # level-off cut: no >= MIN_GAIN relative improvement of the unseen loss in STEP_PATIENCE checks
                if vl < plat["ref"] * (1 - MIN_GAIN) and (not tsw.KL_STOP or vl < plat["ref"] - 1e-3):
                    plat["ref"], plat["n"] = vl, 0
                else:
                    plat["n"] += 1
                    if STEP_PATIENCE and not l1_ and plat["n"] >= STEP_PATIENCE and step >= MIN_STEPS:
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
                if ema:
                    ema.__exit__()
                if CK is not None:
                    ck_save(step + 1)
            step += 1
        rep.setdefault("unseen loss after each round", []).append(round(vl, 3))
        rep.setdefault("agrees with teachers after each round", []).append(round(agree, 3))
        if ho_ is not None:
            rep.setdefault("held-out KL after each round", []).append({"which move": round(ho_["which"], 4), "move now": round(ho_["go"], 4),
                                                                       "total": round(ho_["total"], 4)})
        rep["unseen loss is"] = ("held-out KL, which move + move now" if tsw.KL_STOP else
                                 "the two-part loss (which move over the moves + move now)" if tsw.GO else "cross-entropy against the one-softmax target")
        keep_last_ = os.environ.get("CONDUCTOR_KEEP_LAST", "0") == "1"   # 2026-12-20 test: grade the last weights
        if keep_last_:
            rep["kept weights"] = f"the last ones (step {step}), CONDUCTOR_KEEP_LAST"
        if best_state is not None and rounds == 1 and not keep_last_:   # the best weights, not the last ones
            cnet.load_state_dict(best_state)
        g1, g2 = gate_now()
        if tsw.EXAM:                                          # C3b: does it do what its teachers do, where its own play took it?
            ex_i, ex_what = TG.exam_rows(moms, va)
            cnet.eval()
            sc_x, ml_x = scores(torch.tensor(ex_i, device="cuda", dtype=torch.long))
            cnet.train()
            fit_ = TG.net_vs_teacher([F_[ex_i] for F_ in FLK], R["Tb"][rids[ex_i]], R["emp"][rids[ex_i]],
                                     TG.net_pick(sc_x, ml_x, R["emp"][rids[ex_i]], tsw.GO), best[ex_i], device="cuda")
            rep.setdefault("net against its teachers, after each round", []).append(dict(fit_, round=r + 1, on=ex_what))
            for b_ in fit_["rows that do not fit"]:
                print(f"fit | round {r + 1} | {b_['row']} | {b_['what']}: net {b_['net']} against teachers {b_['teachers']}", flush=True)
            if not fit_["fits"]:                              # no further round on a net that does not fit its teachers
                rep["stopped: the net does not fit its teachers after round"] = r + 1
                stop_now = True
            del sc_x, ml_x
        if w_stems:                                           # stem gains on missions it never trained on
            cnet.eval()
            vb = va_t[:min(256, 2 * micro["score"])]

            def gains_():                                     # in pieces like the rest (2026-12-26: all at once it ran out of
                out_ = []                                     # memory after the learning, with the net already made)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    for k_ in range(0, len(vb), micro["score"]):
                        v_ = vb[k_:k_ + micro["score"]]
                        Xv, mv_, ev = build(v_)
                        m2 = mv_.repeat_interleave(A, 0)
                        out_.append(cnet(norm(Xv.reshape(len(v_) * A, TMAX, -1), m2), m2, ev.reshape(len(v_) * A, -1), stems=True)[2]
                                    .float().view(len(v_), A, 3)[:, 0])
                return torch.cat(out_)
            err = (fit_mem("score", gains_) - STG[vb]).abs().mean(0)
            cnet.train()
            rep.setdefault("stem gains error vs teacher, unseen (drums, bass, top)", []).append([round(float(v), 3) for v in err])
        rep.setdefault("gate after each round (moments, transitions)", []).append([g1, g2])
        dash.spark("gate: moments", g1, x=r + 1)
        dash.spark("gate: transitions", g2, x=r + 1)
        if (g1 + g2) / 2 > best_gate:                          # P3: keep the best HELD-OUT gate, not teacher agreement
            best_gate, gate_round = (g1 + g2) / 2, r + 1
            gate_state = {k: v.detach().clone() for k, v in cnet.state_dict().items()}
            torch.save({"state": gate_state, "mu": mu.cpu(), "sd": sd.cpu(), "F": FC, "ev": NEV, "fore": NFC, "foresee": fore_ck["state"] if NFC else None, "fore_at": fore_ck["at"] if NFC else None, "joins": JOINS, "ne": NE, "free": GRF.FREE, "tiers": os.environ.get("CONDUCTOR_TIERS", "0") == "1", "end": NEND, "nst": NS, "air": NAIR,
                        "theta": prev_theta, "cooldown": COOLDOWN, "version": 3, "round": r + 1, "gate": [g1, g2], "stems": bool(w_stems),
                        "go": int(tsw.GO), "mark_split": int(tsw.MARK_SPLIT), **NH.pack()},
                       _night_best(sfx))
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
    rg_pick, rg_rows = pv, np.arange(len(va))
    if tsw.GO:                                                # what it plays: move now? then its best move, else keep
        sc_v, ml_v = scores(va_t)
        pv = TG.composite_pick(sc_v, ml_v, R["nomove"][va_t])
        rep["move now, unseen missions"] = TG.go_numbers(ml_v, torch.as_tensor(R["ygo"][va], device=ml_v.device))
        rg_pick = TG.composite_pick(sc_v, torch.ones_like(ml_v), R["nomove"][va_t])     # its best move, wherever the teachers move
        rg_rows = np.flatnonzero(R["ygo"][va])
        del sc_v, ml_v
    rep["net train s"] = round(time.time() - t0, 1)
    rep["net picks the teachers' best move (unseen missions)"] = round(float((pv == best[va]).mean()), 3)
    # A4: "within 10 % of best" was always 1.0 (the empty slots' -1e4 made every real move "within 10 %"). Regret instead:
    # (the teachers' best - its pick) / the spread of the teachers' scores over the decision's real moves
    va_n = np.array(va)
    rep["regret vs the teachers, unseen (real moves only)"] = TG.regret(
        S[va_n[rg_rows]], rg_pick[rg_rows], (S[va_n[rg_rows]] > -5e3) & ((R["nomove"][va_t].cpu().numpy()[rg_rows] == 0) if tsw.GO else True), "cuda")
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
    if tsw.GO:                                                # no threshold: the move-now output itself says yes above 0
        theta = 0.0
    nb_p = _night_best(sfx)      # the kept checkpoint gets ITS threshold (it had the old net's)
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

    if GRF.FREE:
        theta = 0.0                                           # no threshold: it moves when a move beats staying
        pick = sv.argmax(1)
        seq = pick[order] != 0
        rep["moves when a move beats staying (share of decisions, unseen)"] = round(float(seq.mean()), 3)
        ix_ = np.array(va)
        arg = ([F_[ix_] for F_ in FLK], R["Tb"][rids[ix_]], R["emp"][rids[ix_]])
        sv[arg[2]] = -1e9
        rep["exam: your points, unseen missions, no rules"] = {"this net": FB.exam(*arg, sv.argmax(1)), "the teachers": FB.exam(*arg, best[va])}
        if tsw.GO:                                            # as it plays: the move-now output decides whether, the scores which
            rep["moves when a move beats staying (share of decisions, unseen)"] = round(float((pv[order] != 0).mean()), 3)
            rep["exam: your points, unseen missions, no rules"]["this net"] = FB.exam(*arg, pv)
        if init:                                              # the net it started from, same moments, same moves, no rules either
            st1 = {k_: v_.detach().clone() for k_, v_ in cnet.state_dict().items()}
            cnet.load_state_dict(st0)
            s0_ = scores(va_t)[0].cpu().numpy()
            if tsw.GO:
                q0_ = scores(va_t)
            cnet.load_state_dict(st1)
            s0_[arg[2]] = -1e9
            rep["exam: your points, unseen missions, no rules"]["before: " + os.path.basename(init)] = FB.exam(*arg, s0_.argmax(1))
            if tsw.GO:
                rep["exam: your points, unseen missions, no rules"]["before: " + os.path.basename(init)] = FB.exam(
                    *arg, TG.composite_pick(q0_[0], q0_[1], R["nomove"][va_t]))
        for nm_ in FB.POINTS:
            print("exam |", nm_[0], "|", {k_: v_[nm_[0]] for k_, v_ in rep["exam: your points, unseen missions, no rules"].items()}, flush=True)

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
    torch.save({"state": cnet.state_dict(), "mu": mu.cpu(), "sd": sd.cpu(), "F": FC, "ev": NEV, "fore": NFC, "foresee": fore_ck["state"] if NFC else None, "fore_at": fore_ck["at"] if NFC else None, "joins": JOINS, "ne": NE, "free": GRF.FREE, "tiers": os.environ.get("CONDUCTOR_TIERS", "0") == "1", "end": NEND, "nst": NS, "air": NAIR,
                "theta": theta, "cooldown": COOLDOWN, "version": 3, "stems": bool(w_stems),
                "go": int(tsw.GO), "mark_split": int(tsw.MARK_SPLIT), **NH.pack()},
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
    elif a and a[0] == "teacher":                             # teacher <recordings|all> [songs] [copies] [every s]: the teachers'
        n = None if len(a) < 2 or a[1] == "all" else int(a[1])    # exam alone, no net is trained; exit 3 when they fail it
        with job("conductor_net teacher", need_mb=6000):
            rep_ = run(n, int(a[2]) if len(a) > 2 else 5, 0, copies=int(a[3]) if len(a) > 3 else 4,
                       every_s=float(a[4]) if len(a) > 4 else 2.0, teacher_only=True)
        print(json.dumps({k_: rep_[k_] for k_ in rep_ if k_.startswith("teacher exam: ")}, indent=1))
        sys.exit(0 if rep_["teacher exam: passes"] else 3)
