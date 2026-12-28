"""What the user wants, as wins and losses the net learns from. Training only: nothing here runs in the game.

2026-12-13 user: "you keep avoiding actually putting my feedback points in as training and keep doing it as deterministic
stuff ... No administration shackles. Any shackles that you already have in place I need you to remove and find a way to
train those rules for the AI."

One entry of POINTS per thing the user said: when it applies, which moves win, which lose. A new point is a new entry - it
changes the learning only, not the renders, so it costs a relearn and not a whole run. The net gets every kind of move offered
(conductor_net.candidates with CONDUCTOR_FREE), also the bad ones, and `exam` counts on missions it never trained on how often
it still picks a losing one with no rule in the way.

`table` is what the net itself sees of a move, live as well: what kind of part is playing, what kind it would land in, whether
the song has anything bigger. The old rules read exactly this; the net never could."""
from __future__ import annotations

import os

import numpy as np

ROLES = ("explore", "bridge", "build", "skirmish", "horde", "peak")
SKIRMISH, HORDE = 3, 4
PLACES = ("hot", "bridge", "calm")                       # sections.kind_of
COLS = [f"lands {r}" for r in ROLES] + [f"lands {p}" for p in PLACES] + \
    ["song change", "in-song", "stems", "starts on bar", "lands on bar", "bars long", "lands at peak", "music left"] + \
    [f"now {r}" for r in ROLES] + [f"now {p}" for p in PLACES] + \
    ["song has horde+", "song has skirmish+", "song has calm", "at peak", "since move", "known"] + \
    ["song has peak", "lands after", "new song has horde+"]                     # 2026-12-14; new ones go last: an older net reads the first ones only
from .tiers import COLS as _TCOLS                                               # 2026-12-14 event tiers (nn/tiers.py)
TB = len(COLS)
COLS = COLS + _TCOLS + ["intense part in", "song played lately", "calm part in", "stems melody out", "stems clash", "music out"]   # 2026-12-14: how soon the calm part runs into an intense one;
#                                                          how often a new song already played this session (0..3+);
#                                                          2026-12-15: how soon the intense part runs into a calm one
TE = TB + len(_TCOLS)
from . import state_in as _SI                                                   # 2026-12-19 (plan B2): the net's own state
if _SI.MUSIC_BACK:                                       # CONDUCTOR_MUSIC_BACK=1: the row is the "music back on the next bar" move
    COLS = COLS + ["music back"]
# 2026-12-20 pass 24 (docs/goals.md "Change before the song does", "Move size by situation", "Hub"). All off by default.
#   CONDUCTOR_FB_AHEAD=1         teachers only: the move lands before the song's own next part if that part won't fit the
#                                crowd when it arrives; running into it and leaving after is a miss (FLAGS_A, points below)
#   CONDUCTOR_FB_CROWD_NOJUMP=1  teachers only: the song's position only moves to keep / change the intensity
#   CONDUCTOR_HUB_TRAIN=1        teachers + two net inputs (the last two columns): in the hub, calm songs and calm parts only
AHEAD = os.environ.get("CONDUCTOR_FB_AHEAD", "0") == "1"
NOJUMP = os.environ.get("CONDUCTOR_FB_CROWD_NOJUMP", "0") == "1"
HUB = os.environ.get("CONDUCTOR_HUB_TRAIN", "0") == "1"
P24 = AHEAD or NOJUMP or HUB
if HUB:                                                  # the net must know it is in the hub (live: m["hub"], set by the director)
    COLS = COLS + ["in the hub", "lands in a calm song"]
# 2026-12-21 pass 25 (docs/goals.md "Staying at the same intensity"; nn/loops.py has the rule, the window and the switches).
#   CONDUCTOR_SHORT_LOOPS=1  two net inputs (last): how long the music stays at its intensity from where a move lands (the
#                            rows that stay: from here), and how soon the song's own next explore / bridge part comes
#   CONDUCTOR_FB_LOOP=1      teachers only: FLAGS_L and the points under "pass 25" below (needs CONDUCTOR_FB_AHEAD=1)
from . import loops as LP
if LP.ON:
    COLS = COLS + ["fits on for", "own calm part in"]
# 2026-12-21 (CONDUCTOR_HEARD, nn/heard.py): four net inputs, the last ones: seconds of intense / between / calm music heard from
# the decision to the landing, and of anything outside the intensities the move goes between
from . import heard as HD
if HD.ON:
    COLS = COLS + list(HD.COLS)
# 2026-12-25 (CONDUCTOR_MORE_BLENDS, nn/more_blends.py): one net input, the last: this very blend was used a moment ago
from . import more_blends as MB
if MB.ON:
    COLS = COLS + [MB.COL]
# 2026-12-25 (CONDUCTOR_REAL_FIGHT, nn/fight.py): the last blow, what holds the player; and the points / flags that go with them
from . import fight as FT
from . import clash as CL                        # 2026-12-26 (CONDUCTOR_CLASH): who is together, and when they clash; off: fight.py's own
if FT.ON:
    COLS = COLS + list(FT.COLS)
LOOP = LP.TEACH and AHEAD
N = len(COLS)
C = {c: i for i, c in enumerate(COLS)}
BAR_TOL = 0.08
END_S = 18.0


def _song(key: str, st: dict) -> dict:
    from . import gpu_routes as GR
    f = st.get("_fb")
    if f is None:
        db = np.asarray(st["db"], np.float64)
        f = st["_fb"] = {"db": db, "bar": float(np.median(np.diff(db))) if len(db) > 8 else None,
                         "big": bool(GR.parts(key, True, True)), "hot": bool(GR.parts(key, True)), "calm": bool(GR.parts(key, False)),
                         "peak": bool(GR.peaks(key)) and bool(GR.parts(key, True, True))}
    return f


def _on(f: dict, t: float) -> bool:
    if f["bar"] is None:
        return True                                      # no bar grid to be off
    i = int(np.searchsorted(f["db"], t))
    return any(abs(f["db"][j] - t) <= BAR_TOL for j in (i - 1, i) if 0 <= j < len(f["db"]))


HOT_S = 24.0


def _hot_in(st, p: float, rate: float = 1.0) -> float:
    """1 = the calm part playing is about to run into an intense part of the song, 0 = not within HOT_S s (or it's intense now)."""
    from . import gpu_routes as GR
    up = lambda r: r in ("skirmish", "horde", "peak")
    if up(GR.role_at(st, p)):
        return 0.0
    nxt = next((s[0] for s in st["sec"] if s[0] > p + 0.05 and up(s[2])), None)
    return 0.0 if nxt is None else float(max(0.0, 1.0 - (nxt - p) / rate / HOT_S))


def _calm_in(st, p: float, rate: float = 1.0) -> float:
    """2026-12-15 user: the mirror of _hot_in - 1 = the intense part playing is about to run into a calm part of the song, 0 = not
    within HOT_S s (or it's calm now)."""
    from . import gpu_routes as GR
    up = lambda r: r in ("skirmish", "horde", "peak")
    if not up(GR.role_at(st, p)):
        return 0.0
    nxt = next((s[0] for s in st["sec"] if s[0] > p + 0.05 and not up(s[2])), None)
    return 0.0 if nxt is None else float(max(0.0, 1.0 - (nxt - p) / rate / HOT_S))


def plays(m: dict, key: str) -> int:
    """How often this song already started lately. Live: the director counts (m["plays"]); training: made up per moment
    (m["plays_seed"]), as a session would have it - most songs not yet, some once, a few again and again."""
    if "plays" in m:
        return int(m["plays"].get(key, 0))
    if "plays_seed" in m:
        import zlib
        u = (zlib.crc32(f"{key}|{m['plays_seed']}".encode()) % 1000) / 1000.0
        return 0 if u < 0.6 else 1 if u < 0.8 else 2 if u < 0.9 else 3
    return 0


def table(m: dict, cands: list) -> np.ndarray:
    """(moves, N): the moment's columns on every row, each move's own on its row."""
    from . import conductor_net as CN, gpu_routes as GR
    from .. import sections as SEC
    S, DEC = GR.struct(), CN.DEC
    out = np.zeros((len(cands), N), np.float32)
    st = S.get(m["key"])
    if st is None:
        return out
    a, p = _song(m["key"], st), m["pdec"]
    role = GR.role_at(st, p)
    if role in ROLES:
        out[:, C["now " + role]] = 1
    out[:, C["now " + SEC.kind_of(m["key"], role, p)]] = 1
    out[:, C["song has horde+"]], out[:, C["song has skirmish+"]], out[:, C["song has calm"]] = a["big"], a["hot"], a["calm"]
    out[:, C["at peak"]] = GR.at_peak(m["key"], p) and GR.at_peak(m["key"], p + 2.0)
    # since its last move of any kind, stem moves too (live: the director's clock; training: drawn, conductor_net.run)
    sw = DEC - float(m["cur"]["t0"]) if m["pre"] else 1e9
    out[:, C["since move"]] = min(40.0, max(0.0, min(sw, float(m.get("since_move", 1e9))))) / 40.0
    out[:, C["known"]], out[:, C["song has peak"]] = 1, a["peak"]
    npre = len(m["pre"])
    from . import tiers as TI
    out[:, TB:TE] = TI.moment_cols(m)
    out[:, C["intense part in"]] = _hot_in(st, p, float(m["cur"].get("rate", 1.0)))
    out[:, C["calm part in"]] = _calm_in(st, p, float(m["cur"].get("rate", 1.0)))
    if FT.ON:
        out[:, C[FT.COLS[0]]:C[FT.COLS[0]] + len(FT.COLS)] = FT.cols(m)
    if HUB:
        out[:, C["in the hub"]] = float(bool(m.get("hub")))
    if LP.ON:
        r_, hub_ = float(m["cur"].get("rate", 1.0) or 1.0), bool(m.get("hub"))
        out[:, C["fits on for"]] = min(1.0, LP.lasts(st, p, hub_) / r_ / LP.LEFT_S)
        tc_ = LP.to_calm(st, p)
        out[:, C["own calm part in"]] = 0.0 if not tc_ else max(0.0, 1.0 - tc_ / r_ / LP.LEFT_S)
    for i, c in enumerate(cands):
        if i == 0 or c[0].endswith("stays)"):
            continue
        r, ct, segs = out[i], float(c[4]), c[1]
        if c[6] in ("layer", "insert"):                  # a piece of the song on top / a short insert of another part
            r[TB:TE] += TI.move_cols(c)
            on = _on(a, p + ct - DEC)
            r[C["starts on bar"]], r[C["lands on bar"]], r[C["lands after"]] = on, on, min(1.0, max(0.0, ct - DEC) / 16.0)
            if c[6] == "insert":
                to = c[0].rsplit(" ", 1)[-1]
                if to in ROLES:
                    r[C["lands " + to]] = 1
            continue
        if _SI.MUSIC_BACK and _SI.is_back(c):            # music back: neither a remix nor a blend - the points name it itself
            r[C["music back"]] = 1
            on = _on(a, p + (ct - DEC) * float(m["cur"].get("rate", 1.0)))
            r[C["starts on bar"]], r[C["lands on bar"]] = on, on
            continue
        if c[6] == "stem remix":
            r[C["stems"]] = 1
            # 2026-12-15 audit: rules that used to sit on top of the net, now training teachers only. "melody out" = the
            # micro-lull move (drums + bass carry on); "clash" = stem_room found the song already drops that part there
            g_ = (segs[-1].get("gains") or {})
            r[C["stems melody out"]] = min([v for _, v in g_.get("top") or [(0, 1.0)]]) < 0.5
            r[C["music out"]] = c[0].startswith("dj: music out")
            try:
                from . import stem_room as SRM
                r[C["stems clash"]] = bool(SRM.move_clash(m["key"], p, g_, DEC))
            except Exception:
                pass
            lay = (c[2].get("layers") or [{}])[0]
            t0, t1 = float(lay.get("t0", ct)), float(lay.get("t1", ct))
            r[C["starts on bar"]], r[C["lands on bar"]] = _on(a, p + t0 - DEC), _on(a, p + t1 - DEC)
            r[C["bars long"]] = min(4.0, (t1 - t0) / (a["bar"] or 2.0)) / 4.0
            continue
        key = c[5] or m["key"]
        land = next((s for s in reversed(segs[npre:]) if s.get("t1", 1e9) >= 1e3 and s["key"] == key), None)
        sb = S.get(key)
        if land is None or sb is None:
            continue
        b, rate = _song(key, sb), float(land.get("rate", 1.0))
        t = float(land["at"]) + (ct - float(land["t0"])) * rate
        r[C["song change" if c[6] in CN.SONG_CHANGE else "in-song"]] = 1
        if MB.ON:
            r[C[MB.COL]] = MB.worn(m, MB.style_of(c))
        if c[6] in CN.SONG_CHANGE:
            r[C["song played lately"]] = min(3, plays(m, key)) / 3.0
        t_sw = segs[npre]["t1"] if segs[npre].get("t1", 1e4) < 1e3 else ct
        r[C["starts on bar"]], r[C["lands on bar"]] = _on(a, p + float(t_sw) - DEC), _on(b, t)
        # 2026-12-15 audit: a blend's length (its start to where it lands), so "a fight gets a fast move" can see long blends
        # (it was only ever set for stem moves: every blend counted as fast)
        r[C["bars long"]] = min(4.0, max(0.0, float(ct) - float(t_sw)) / (a["bar"] or 2.0)) / 4.0
        to = GR.role_at(sb, t + 0.05)
        if to in ROLES:
            r[C["lands " + to]] = 1
        r[C["lands " + SEC.kind_of(key, GR.role_at(sb, t + 0.3), t + 0.3)]] = 1
        r[C["lands at peak"]] = GR.at_peak(key, t + 0.05)
        r[C["lands after"]] = min(1.0, max(0.0, ct - DEC) / 16.0)
        r[C["new song has horde+"]] = key != m["key"] and b["big"]
        r[C["music left"]] = min(1.0, max(0.0, sb["len"] - t) / 120.0)
        if HUB:
            r[C["lands in a calm song"]] = calm_song(key)
        if LP.ON:
            r[C["fits on for"]] = min(1.0, LP.lasts(sb, t + 0.05, bool(m.get("hub"))) / LP.LEFT_S)
        if HD.ON:
            w_ = HD.path(m, c)
            if w_ is not None:
                for nm_, x_ in zip(HD.COLS, HD.seconds(w_)):
                    r[C[nm_]] = min(1.0, x_ / HD.SPAN_S)
    return out


LOUD_BRIDGE_DEF = 0.45


def calm_song(key: str) -> bool:
    """2026-12-20 (CONDUCTOR_HUB_TRAIN): a calm song as the live director's _calm_song has it - at least half of its length (75 % until 2026-12-23)
    in parts that serve "calm" (song_roles.serves: explore or bridge, a loud bridge not) - read from the song structure.
    (The structure has no "wrong music" marks: a part marked wrong for calm counts as calm here.)"""
    from . import gpu_routes as GR
    st = GR.struct().get(key)
    if st is None:
        return False
    if "_calm_song" not in st:
        try:
            from ..song_roles import LOUD_BRIDGE as lb
        except Exception:
            lb = LOUD_BRIDGE_DEF
        tot = sum(float(s1) - float(s0) for s0, s1, _, _ in st["sec"])
        calm = sum(float(s1) - float(s0) for s0, s1, r, e in st["sec"] if r in ("explore", "bridge") and not (r == "bridge" and e >= lb))
        st["_calm_song"] = bool(tot > 0 and calm >= 0.5 * tot)
    return st["_calm_song"]


FLAGS = ("boss", "horde", "fight", "lull", "up", "down", "may", "due", "ending", "song_s", "calls", "part_ends")
# 2026-12-19 user interview (docs/goals.md "How conflicts are settled"). Training only, opt-in: CONDUCTOR_GOALS_1219=1 adds
# these flags and swaps in POINTS_1219 below. Off, everything here is exactly as before.
GOALS = os.environ.get("CONDUCTOR_GOALS_1219", "0") == "1"
# 2026-12-22 user (approved): one answer per moment, whatever the answer was. On the held-out missions 241 of 444 answered moments
# were answered twice, most often a jump or a remix and then a hit on top: "since accent" counts hits and inserts only, so the
# teachers still paid for that hit. CONDUCTOR_FB_ONE_ANSWER=1 (training only) adds the flag "held" and lays _one over the points.
ONE = os.environ.get("CONDUCTOR_FB_ONE_ANSWER", "0") == "1"
# 2026-12-22 (audit; training only): "answered already" by the scoreboard's own rule. held() let any hit < 8 s ago count, whatever it
# answered and however late, and knew major / medium only: over half of the net's wrong "no"s sat under it.
# CONDUCTOR_FB_HELD2=1 (needs ONE): only an answer heard by its moment's next bar line counts, for 8 s, against moments no
# bigger than that one by (tier, reflex.PRIO); and an answer is only paid when it is heard in time (nn/scoreboard._measure).
HELD2 = ONE and os.environ.get("CONDUCTOR_FB_HELD2", "0") == "1"
if ONE:
    FLAGS = FLAGS + ("held",)
# 2026-12-23 user (training only): CONDUCTOR_FB_FILL=1 (needs HELD2 for the extra column, and FILL_JOIN for the moves): a needed jump
# from an intense part to an intense one goes through one bar of drums. CONDUCTOR_FB_INTRO=1: another song gets 4 bars or more.
FILL = HELD2 and os.environ.get("CONDUCTOR_FB_FILL", "0") == "1"
INTRO = os.environ.get("CONDUCTOR_FB_INTRO", "0") == "1"
N_EXTRA = 1 + FILL + (len(CL.KIND) if FT.ON else 0)      # heard_table's columns
# 2026-12-23 (training only): CONDUCTOR_FB_BEGUN=1 (needs FB_LOOP): a song under a minute old loops, it is not left for another one.
BEGUN = os.environ.get("CONDUCTOR_FB_BEGUN", "0") == "1"
BEGUN_S = 60.0
if HELD2:
    FLAGS = FLAGS + ("due_in", "due_build")          # s until the open moment's bar line (a build: 4 s)
if FT.ON:
    FLAGS = FLAGS + CL.FLAGS                             # (behind "held" / the open moment)
FLAGS_X = ("bar_s", "crowd8", "bigger", "foreseen")
HORDE_COUNT = os.environ.get("CONDUCTOR_HORDE_COUNT", "0") == "1"   # 2026-12-21 user: a horde is the moment (reflex.py), not every swing of 12
CROWD_JUMP = 1e9 if HORDE_COUNT else 12.0                # 2026-12-19 user: a crowd change of 12+ near within 4 s is a moment (8 fired ~5.5/min)
PILE_S = 8.0                   # after an answer, smaller / equal moments are let go this long
NEXT_BAR_TOL = 0.3               # s: a move heard this late after the next bar line still answers on it
TIER_RANK = {"major": 3, "medium": 2, "minor": 1}


def held(m: dict) -> bool:
    """The moment was answered already: a hit / insert < PILE_S s ago, or a move (jump, song change, remix) heard < PILE_S s ago
    (or about to be heard: 2 in 5 were ordered before the moment they answered) that fell on a major / medium moment - and the
    moment now is not a bigger one than the one answered."""
    from . import conductor_net as CN
    from .tiers import now_moment
    mo, cur = m.get("mo") or [], now_moment(m.get("mo"))
    rank = lambda lo, hi: max([TIER_RANK[x[2]] for x in mo if x[2] in ("major", "medium") and lo <= x[0] <= hi], default=0)
    over = lambda ago, was: cur is not None and cur[0] < ago and TIER_RANK.get(cur[2], 0) > was
    sa, sm = float(m.get("since_accent", 1e9)), float(m.get("since_move", 1e9))
    if sa < PILE_S and not over(sa, rank(sa, sa + 4.0)):
        return True
    if sm >= 40.0:
        return False
    ha = min([sm] + [a for a in (CN.DEC - float(r[1]) for r in m.get("runs") or []) if a <= sm + 0.5])   # s since it was heard
    was = rank(ha - NEXT_BAR_TOL, ha + 4.0)
    return ha < PILE_S and was > 0 and not over(ha, was)


LATE_BAR_S = 0.5               # s: a moment this close before a bar line may be answered on the one after it (2026-12-22 user)
BUILD_S = 4.0                  # s: a first horde may be answered by a build this late (goal_check.BUILD_S)
NO_DUE = -99.0


def answers(m: dict):
    """What it already did, as [(s ago at the most, s ago at the least)] each may have been heard (negative: still to be
    heard): its blends and remixes from the bar they start on, an insert from its bar, a hit from the order on (0.18 to ~0.7 s later: the next beat)."""
    from . import conductor_net as CN
    runs = m.get("runs") or ()
    out = [(CN.DEC - float(r[1]),) * 2 for r in runs if r[0] in ("blend", "remix", "insert")]
    sa, sm = float(m.get("since_accent", 1e9)), float(m.get("since_move", 1e9))
    hits = sorted({round(CN.DEC - float(x), 2) for x in m.get("acc") or ()} | ({round(sa, 2)} if sa < 1e8 else set()))
    ins = [CN.DEC - float(r[1]) for r in runs if r[0] == "insert"]
    out += [(h - 0.18, h - 0.7) for h in hits if not any(h - 5.5 <= x <= h + 0.1 for x in ins)]    # (an insert's own bar is known)
    if sm < 1e8 and not any(r[0] in ("blend", "remix", "rest") and CN.DEC - float(r[1]) <= sm + 0.5 for r in runs):
        out.append((sm, sm))                              # a move with no run on record (recorded moments)
    return out


def open_moment(m: dict) -> tuple:
    """(answered already, s until the open moment's bar line, the same for a build) by the scoreboard's rule. The
    open moment: the biggest major / medium one, by (tier, PRIO), of the last few seconds that nobody answered in time and that
    no answer < PILE_S s ago to one as big lets go. NO_DUE: there is none, or its bar line has gone."""
    from . import conductor_net as CN, gpu_routes as GR
    from ..reflex import PRIO
    st, rate = GR.struct().get(m["key"]), float(m["cur"].get("rate", 1.0) or 1.0)
    f = _song(m["key"], st) if st is not None else {}
    bar, db, p = (f.get("bar") or 2.0) / rate, f.get("db"), float(m["pdec"])

    def line(ago):                                         # s from now to the first bar line after a moment `ago` s ago
        if db is not None and len(db) > 8:
            i = int(np.searchsorted(db, p - ago * rate - 1e-3))
            if 0 < i < len(db) and db[i] - (p - ago * rate) <= 2.5 * bar * rate:
                return (float(db[i]) - p) / rate
        return bar - ago
    size = lambda x: (TIER_RANK[x[2]], PRIO.get(x[1].split(" ")[0] if x[1].startswith("crowd") else x[1], 5))
    big = lambda x: x[1] in ("crowd", "horde") and x[2] == "major"
    mo = sorted([x for x in m.get("mo") or () if x[2] in ("major", "medium")], key=lambda x: -x[0])
    heard, done, opened = answers(m), [], []
    for x in mo:                                           # the oldest first, as the scoreboard goes through them
        ago = float(x[0])
        if any(q >= ago and a - PILE_S <= ago and size(y) >= size(x) for q, a, y in done):
            continue                                       # let go: one as big was answered just before
        end = line(ago)
        if end + ago < LATE_BAR_S:
            end += bar
        hit = [a for a, b in heard if b <= ago + 1e-6 and -a <= end + NEXT_BAR_TOL]
        if hit:
            done.append((ago, min(ago, max(hit)), x))
        else:
            opened.append((size(x), end, BUILD_S - ago if big(x) else end))
    live = [o for o in opened if max(o[1], o[2]) + NEXT_BAR_TOL > 0.0]
    if live:
        z, end, bld = max(live)
        return False, end, max(end, bld)
    # nothing open: another answer now would be a second one, or a hit on top of the last hit
    return any(a < PILE_S for _, a, _ in done) or float(m.get("since_accent", 1e9)) < PILE_S, NO_DUE, NO_DUE


def heard_table(moms: list, cands: list) -> np.ndarray:
    """(moments, moves, 1): s from the decision until each move is first heard - a blend from its start, not from where it lands
    (`lands after`). For the teachers only: laid behind the table's own columns, which are the net's inputs too."""
    from . import conductor_net as CN
    out = np.zeros((len(moms), max(map(len, cands)), N_EXTRA), np.float32)       # (FILL: + is it the one-bar drum fill)
    for i, (m, cs) in enumerate(zip(moms, cands)):
        n = len(m["pre"])
        if CL.ON:                                            # where the song's own drop, or the one a move brings, is heard
            out[i, :, 2 + FILL:4 + FILL] = CL.moves(m, None)
            for j, c in enumerate(cs):
                out[i, j, 2 + FILL:4 + FILL] = CL.moves(m, c)
        for j, c in enumerate(cs):
            if j == 0 or c[0].endswith("stays)"):
                continue
            t = float(c[4])
            if FILL and "[fill1]" in c[0]:
                out[i, j, 1] = 1.0
            if c[6] == "stem remix":
                t = float(((c[2].get("layers") or [{}])[0]).get("t0", t))
            elif c[6] not in ("layer", "insert") and len(c[1]) > n and c[1][n].get("t1", 1e4) < 1e3:
                t = float(c[1][n]["t1"])
            out[i, j, 0] = max(0.0, t - CN.DEC)
            if FT.ON:                                        # when it is over (low_s: conductor_net, from the render)
                out[i, j, 1 + FILL] = FT.ends(m, c, out[i, j, 0])
    return out


def _extra_flags(m: dict) -> list:
    """FLAGS_X for one moment: the playing song's bar (s); the crowd grew / shrank by 8+ near in the last 4 s; the moment now
    is bigger than the one the last answer (< PILE_S s ago) answered; a crowd is foreseen while it is still calm."""
    from . import conductor_net as CN, gpu_routes as GR
    from .decisions import TICK
    from .tiers import NOW_S, now_moment
    st = GR.struct().get(m["key"])
    bar = (_song(m["key"], st).get("bar") if st is not None else None) or 2.0
    g, d = m["game"], int(CN.DEC / TICK)
    c8 = 0.0
    if len(g) > d:
        w = FT.near(m)[max(0, d - int(4.0 / TICK)):d + 1]
        c8 = float(w[-1] - w.min() >= CROWD_JUMP or w.max() - w[-1] >= CROWD_JUMP)   # 2026-12-19 user: 12+, not 8
    mo = m.get("mo") or []
    sa = float(m.get("since_accent", 1e9))
    cur = now_moment(mo)
    bigger = 0.0
    if sa < PILE_S and cur is not None and cur[0] < sa:
        prev = [TIER_RANK.get(x[2], 0) for x in mo if sa <= x[0] <= sa + 4.0]
        bigger = float(TIER_RANK.get(cur[2], 0) > max(prev, default=0))
    seen = any(x[1] == "coming" and x[0] <= NOW_S for x in mo) and CN.past_level(m, 10.0) <= CN.LULL
    return [float(bar), c8, bigger, float(seen)]


# 2026-12-19 (plan B1, issue I1): "music out" is scored over its whole length. Training only, opt-in:
# CONDUCTOR_FB_REST_SPAN=1 adds FLAGS_R to every moment - what the recording holds over the bars each rest on offer would
# cover - and changes / adds the points in _CHANGED_REST / _NEW_REST. The teacher sees the future here and the net does not,
# so what it can learn is "rest only when it is clearly a lull" and "bring the music back as enemies arrive"; that is wanted.
# Nothing of this reaches `table` (the net's inputs).
REST_SPAN = os.environ.get("CONDUCTOR_FB_REST_SPAN", "0") == "1"
FLAGS_R = ("rest_hot0", "rest_hot1", "rest_hot2", "resting", "run_hot", "arrive_s")
HOT_NEAR = 8.0                   # enemies within 20 m from which a bar counts as "a crowd"
HOT_SHARE = 0.5                  # ... for this share of the bar; a boss or a major moment inside it always counts
HOT_HOLD_S = 1.0                 # "enemies arrive" = that many near, held this long (or a boss, or a major moment)
SPAN_STEP = 0.2                  # s between crowd samples
REST_BACK_S = 1.5                # the music-out move's own return ramp (conductor_net.dj_stems): part of its last bar
ARRIVE_MAX = 60.0                # how far ahead "enemies arrive" looks; nothing by then = 999
_FUT: dict = {}                  # recording -> {"st": [(t, near, boss)] per replayed stretch, "major": times of major moments}


def set_future(miss, timelines=None) -> None:
    """Training (conductor_net.run, before the moments are flagged): what each recording holds after a decision.
    miss: [(recording, rows)] as selftrain.missions gives them; timelines: {recording: tiers.timeline} (tests), else read."""
    from . import tiers as TI
    _FUT.clear()
    for name, rows in miss:
        t = np.array([r["t"] for r in rows], np.float64)
        if not len(t):
            continue
        near = np.array([float(r.get("foe20") or 0.0) for r in rows], np.float32)
        boss = np.array([r.get("game") == "boss" or r.get("dir") == "boss" for r in rows], bool)
        _FUT.setdefault(name, {"st": [], "major": np.zeros(0)})["st"].append((t, near, boss))
        _FUT[name].setdefault("eng", []).append(CL.engaged_at(name, t) if CL.ON and not CL._LISTING else _eng_rows(t, rows))
    for name, d in _FUT.items():
        tl = timelines.get(name, []) if timelines is not None else (TI.timeline(name) if TI.ON else [])
        d["major"] = np.array(sorted(float(x) for x, _, tier in tl if tier == "major"), np.float64)


def _eng_rows(t, rows):
    """CONDUCTOR_REAL_FIGHT: is the player in a fight at each replayed row (nn/fight.py); None = off"""
    return FT.engaged(t, [r.get("kills") or 0.0 for r in rows], [r.get("inten") or 0.0 for r in rows]) if FT.ON else None


def _felt(rec: str, t, near, boss):
    """The enemy counts of a recording at game times t as the teachers read them: near enemies nobody fights are no crowd."""
    if not FT.ON:
        return near
    t, eng = np.asarray(t, np.float64), np.zeros(np.shape(t), bool)
    d = _FUT.get(rec) or {}
    for (ts, _, _), e in zip(d.get("st", ()), d.get("eng", ())):
        ok = (t >= ts[0]) & (t <= ts[-1])
        if ok.any():
            eng[ok] = e[np.clip(np.searchsorted(ts, t[ok], side="right") - 1, 0, len(ts) - 1)]
    return FT.cap(near, eng, boss)


def _rec_at(rec: str, t):
    """(near, boss, known) of a recording at game times t. Outside every replayed stretch: 0, False, False."""
    t = np.asarray(t, np.float64)
    near, boss, known = np.zeros(t.shape, np.float32), np.zeros(t.shape, bool), np.zeros(t.shape, bool)
    for ts, nr, bs in (_FUT.get(rec) or {}).get("st", ()):
        ok = (t >= ts[0]) & (t <= ts[-1])
        if ok.any():
            near[ok] = np.interp(t[ok], ts, nr)
            boss[ok] = bs[np.clip(np.searchsorted(ts, t[ok], side="right") - 1, 0, len(ts) - 1)]
            known |= ok
    return near, boss, known


def _load_future(rec: str) -> None:
    """One recording's replayed rows from selftrain's own cache, read only (nothing is replayed, nothing written): for
    callers outside a training run. A recording never replayed is known as "nobody near"."""
    import pickle
    from . import selftrain as ST, tiers as TI
    end = os.environ.get("CONDUCTOR_MISSION_END", "0") == "1"
    _FUT[rec] = {"st": [], "major": np.zeros(0)}
    for suf in ((".rows_end.pkl", ".rows.pkl") if end else (".rows.pkl", ".rows_end.pkl")):
        cp = os.path.join(ST.OUT, rec + suf)
        if os.path.exists(cp):
            with open(cp, "rb") as fh:
                rs = pickle.load(fh)[1]
            for rows in rs:
                t = np.array([r["t"] for r in rows], np.float64)
                if len(t):
                    _FUT[rec]["st"].append((t, np.array([float(r.get("foe20") or 0.0) for r in rows], np.float32),
                                            np.array([r.get("game") == "boss" or r.get("dir") == "boss" for r in rows], bool)))
                    _FUT[rec].setdefault("eng", []).append(CL.engaged_at(rec, t) if CL.ON and not CL._LISTING else _eng_rows(t, rows))
            break
    try:
        tl = TI.timeline(rec) if TI.ON else []
    except OSError:
        tl = []
    _FUT[rec]["major"] = np.array(sorted(float(x) for x, _, tier in tl if tier == "major"), np.float64)


def arrival(rec: str, a: float, b: float):
    """The first game time in [a, b] of a recording at which enemies arrive: HOT_NEAR+ near held HOT_HOLD_S s, a boss, or
    a major moment. None = none there (or the recording's game is not known)."""
    if rec not in _FUT:
        _load_future(rec)
    t = np.arange(float(a), float(b) + SPAN_STEP, SPAN_STEP)
    near, boss, _ = _rec_at(rec, t)
    near = _felt(rec, t, near, boss)
    n = int(round(HOT_HOLD_S / SPAN_STEP))
    hit = boss.copy()
    held = np.convolve((near >= HOT_NEAR).astype(np.float32), np.ones(n, np.float32))[n - 1:] >= n - 1e-3
    hit[:len(held)] |= held
    k = np.flatnonzero(hit)
    first = float(t[k[0]]) if len(k) else None
    mj = _FUT[rec]["major"]
    i = int(np.searchsorted(mj, a)) if len(mj) else 0
    if len(mj) and i < len(mj) and mj[i] <= b:
        first = float(mj[i]) if first is None else min(first, float(mj[i]))
    return first


def _warp_of(m: dict):
    """(time warp r, shift in ticks, crowd scale) of a made-up copy (selftrain.augment); (1, 0, 1) for a real moment."""
    if not m.get("aug"):
        return 1.0, 0.0, 1.0
    if m.get("warp") is not None:
        return tuple(float(x) for x in m["warp"])
    import re
    q = re.search(r"\(made-up x([0-9.]+) crowd x([0-9.]+)\)", m.get("src", ""))
    return (float(q.group(1)), 0.0, float(q.group(2))) if q else (1.0, 0.0, 1.0)


def _ahead(m: dict, c):
    """(near, boss, game time) at clip times c (>= the decision) of one moment. A real moment: its recording. A made-up
    copy: its own strip while that lasts, then the recording it was made from, through the copy's time warp and crowd
    scale (as selftrain.augment built the strip). Where nothing is known: nobody near."""
    from . import conductor_net as CN
    from .decisions import TICK
    c = np.asarray(c, np.float64)
    rec, tg = m["src"].split("@")[0], float(m.get("tg", 0.0) or 0.0)
    if m.get("known"):                                    # 2026-12-27 (nn/known.py): its own past, then the likely future it was given
        rec, tg = m["then"]
        if rec not in _FUT:
            _load_future(rec)
        gt = tg + c - CN.DEC
        near, boss, _ = _rec_at(rec, gt)
        near = _felt(rec, gt, np.minimum(near, 45.0), boss)
        was = c <= CN.DEC
        if was.any():
            k = np.clip(np.rint(c[was] / TICK).astype(int), 0, len(m["game"]) - 1)
            near[was] = FT.near(m)[k]
            boss[was] = (m["game"][k, 3] > 0.5) | (m["game"][k, 8] > 0.5)
        return near, boss, gt
    r, sh, sc = _warp_of(m)
    gt = tg + (c - CN.DEC) / r - sh * TICK
    near, boss, known = _rec_at(rec, gt)
    near = _felt(rec, gt, np.minimum(near * sc, 45.0), boss)
    g18, T = m["game"], int(m.get("T", len(m["game"])))
    g = FT.near(m) / 30.0 if FT.ON else g18[:, 10]
    own = (c <= (T - 1) * TICK) if (m.get("aug") or not known.all()) else np.zeros(c.shape, bool)
    if own.any():                                         # the moment's own strip (what the net is shown of this game)
        k = np.clip(c[own] / TICK, 0, max(0, T - 1))
        lo = np.floor(k).astype(int)
        hi = np.minimum(lo + 1, max(0, T - 1))
        w = k - lo
        near[own] = (g[lo] * (1 - w) + g[hi] * w) * 30.0
        kn = np.rint(k).astype(int)
        boss[own] = (g18[kn, 3] > 0.5) | (g18[kn, 8] > 0.5)
    return near, boss, gt


def _grid(m: dict, span: float) -> dict:
    """What follows the decision of one moment, every SPAN_STEP s for `span` s: running counts of "a crowd near", "a boss"
    and "a major moment" (so any bar's share is two look-ups), and the samples themselves."""
    from . import conductor_net as CN
    n = int(np.ceil(span / SPAN_STEP)) + 1
    near, boss, gt = _ahead(m, CN.DEC + np.arange(n) * SPAN_STEP)
    hot, maj = near >= HOT_NEAR, np.zeros(n, bool)
    mj = (_FUT.get(m["then"][0] if m.get("known") else m["src"].split("@")[0]) or {}).get("major")
    if mj is not None and len(mj):
        i = np.searchsorted(mj, gt)                       # the next major moment at or after each sample
        maj = (i < len(mj)) & (mj[np.clip(i, 0, len(mj) - 1)] < gt + (float(gt[1] - gt[0]) if n > 1 else SPAN_STEP))
    run = lambda x: np.concatenate([[0], np.cumsum(x)])
    return {"n": n, "hot": hot, "boss": boss, "maj": maj, "H": run(hot), "B": run(boss), "M": run(maj)}


def _bars_hot(G: dict, edges, dec: float) -> float:
    """Share of the bars between `edges` (clip times) that are hot: HOT_NEAR+ near for HOT_SHARE of the bar, a boss, or a
    major moment inside it."""
    if len(edges) < 2:
        return 0.0
    k = [int(round((e - dec) / SPAN_STEP)) for e in edges]
    hot = 0
    for i0, i1 in zip(k[:-1], k[1:]):
        i0 = min(max(i0, 0), G["n"] - 1)
        i1 = min(max(i1, i0 + 1), G["n"])
        hot += bool((G["H"][i1] - G["H"][i0]) / (i1 - i0) >= HOT_SHARE or G["B"][i1] > G["B"][i0] or G["M"][i1] > G["M"][i0])
    return hot / (len(k) - 1)


def _rest_edges(meta_k, p: float, L: int, dec: float) -> list:
    """Bar lines (clip times) of the L-bar music-out move at song position p, as conductor_net.dj_stems places it; its
    return ramp is part of the last bar."""
    db = np.asarray(meta_k["db"], float) if meta_k is not None and len(meta_k["db"]) else np.zeros(0)
    nxt = db[db >= p + 0.05]
    e = [dec + float(nxt[i]) - p for i in range(L + 1)] if len(nxt) > L else [dec + 0.5 + 2.0 * i for i in range(L + 1)]
    e[-1] += REST_BACK_S
    return e


def _rest_flags(m: dict) -> list:
    """FLAGS_R for one moment: the hot share of the bars each music-out move on offer would cover (4, 8, 16 bars);
    whether a music-out move of its own is running at the decision (the state, nn/state_in.py), and the hot share of the
    bars it still covers; seconds until enemies arrive (999 = not within ARRIVE_MAX s)."""
    from . import conductor_net as CN
    DEC = CN.DEC
    meta_k, p = CN._meta().get(m["key"]), float(m["pdec"])
    edges = [_rest_edges(meta_k, p, L, DEC) for L in CN.REST_BARS[:3]]
    run = next((r for r in m.get("runs") or () if r[0] == "rest" and r[1] <= DEC + 1e-6 < r[2]), None)
    if run is not None:                                   # the bars its running music-out move still covers
        end = float(run[2])
        db = np.asarray(meta_k["db"], float) if meta_k is not None and len(meta_k["db"]) else np.zeros(0)
        rate = float(m["cur"].get("rate", 1.0))
        inner = [DEC + (float(x) - p) / rate for x in db[(db > p + 0.05) & (db < p + (end - DEC) * rate - 0.05)]]
        edges.append([DEC] + inner + [end + REST_BACK_S])
    G = _grid(m, max([ARRIVE_MAX + HOT_HOLD_S] + [e[-1] - DEC + SPAN_STEP for e in edges]))
    hot = [_bars_hot(G, e, DEC) for e in edges[:len(CN.REST_BARS[:3])]]
    hot += [0.0] * (3 - len(hot))
    run_hot = _bars_hot(G, edges[-1], DEC) if run is not None else 0.0
    n = int(round(HOT_HOLD_S / SPAN_STEP))
    arrive = G["boss"] | G["maj"]
    held = np.convolve(G["hot"].astype(np.float32), np.ones(n, np.float32))[n - 1:] >= n - 1e-3   # held from sample i on
    arrive[:len(held)] |= held
    k = np.flatnonzero(arrive[:int(round(ARRIVE_MAX / SPAN_STEP)) + 1])
    return hot + [float(run is not None), float(run_hot), float(k[0] * SPAN_STEP) if len(k) else 999.0]


# 2026-12-20 pass 24 (CONDUCTOR_FB_AHEAD / _CROWD_NOJUMP / HUB_TRAIN): FLAGS_A, the last flag columns, on every moment when
# any of the three is on. Teachers only: the crowd when the song's next part arrives is read from the recording's future
# (set_future), as the rest-span flags are; the net sees only "intense / calm part in" and its forecast inputs.
FLAGS_A = ("ahead_s", "ahead_need", "ran_into", "ran_need", "hub", "calm_song", "crowd12")
UP_ROLES = ("skirmish", "horde", "peak")
NEED = {"calm": 0.0, "hot": 1.0, "boss": 2.0}          # what the crowd needs: a calm part / a horde-peak part / a peak
AHEAD_NONE = 999.0
RAN_S = 16.0                     # the song itself crossed into the part playing this recently: "ran into" it
FORESEE_S = 8.0                  # an intense part this soon before enemies arrive is a build into the drop: it fits
LULL_NEAR, LULL_S = 3.0, FT.LULL_S if FT.ON else 10.0    # a real lull: this many near or fewer for this long, no boss (G7)
CROWD_S = 4.0                    # a crowd: HOT_NEAR+ near on average over this long (or a boss)
_HUB: dict = {}                  # recording -> [(t0, t1)] stretches on the ship (set_hub; calm or not: hub_calm)


def set_hub(miss) -> None:
    """Training (CONDUCTOR_HUB_TRAIN): which replayed stretches are time on the ship - a stretch that starts in a
    moments.hub_spans span (whether it is calm there is hub_calm's call, moment by moment, as live)."""
    from .. import moments as M
    _HUB.clear()
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    spans = {}
    for name, rows in miss:
        if not rows:
            continue
        if name not in spans:
            p = os.path.join(here, "recordings", name)
            try:
                spans[name] = M.hub_spans(p) if os.path.exists(p) else []
            except Exception:
                spans[name] = []
        t0 = next((r.get("t") for r in rows if isinstance(r.get("t"), (int, float))), None)
        if t0 is None or not any(a - 1.0 <= t0 <= b for a, b in spans[name]):
            continue
        _HUB.setdefault(name, []).append((float(t0), float(rows[-1]["t"])))


def hub_calm(m: dict, zone=None) -> bool:
    """2026-12-20: "calm time in the hub" - ONE definition for training and the game. zone: the game says the player is in
    the hub (live: net_director._stretch() == "hub"); None = training, from the recording (set_hub). Calm: a real lull in
    the moment's own past (LULL_NEAR or fewer near for LULL_S s, no boss: m["game"] columns 10, 3, 8), so a fight in the
    Psykhanium is not "the hub"."""
    if zone is None:
        tg = float(m.get("tg", -1e9) or -1e9)
        zone = any(a - 1.0 <= tg <= b + 1.0 for a, b in _HUB.get(str(m.get("src", "")).split("@")[0], ()))
    if not zone:
        return False
    from .decisions import TICK
    DEC = 10.0                                            # (conductor_net.DEC; not imported: the game calls this too)
    g, d = m["game"], int(DEC / TICK)
    w = g[max(0, d - int(10.0 / TICK)):d + 1]              # (the hub: always 10 s, as net_director's copy)
    if not len(w):
        return True
    return bool(float(w[:, 10].max()) * 30.0 <= LULL_NEAR and not ((w[:, 3] > 0.5) | (w[:, 8] > 0.5)).any())


def hub_of(m: dict) -> bool:
    """The moment is calm time in the hub: m["hub"] when set (training sets it from hub_calm; live: the director), else
    hub_calm(m)."""
    if "hub" in m:
        return bool(m["hub"])
    return hub_calm(m)


def _ahead_k(m: dict, c):
    """_ahead plus whether each sample is known (the recording, or the moment's own strip)."""
    from .decisions import TICK
    c = np.asarray(c, np.float64)
    near, boss, gt = _ahead(m, c)
    if m.get("known"):
        from .conductor_net import DEC
        return near, boss, _rec_at(m["then"][0], gt)[2] | (c <= DEC)
    _, _, known = _rec_at(m["src"].split("@")[0], gt)
    T = int(m.get("T", len(m["game"])))
    return near, boss, known | (c <= (T - 1) * TICK)


def need_at(m: dict, c: float):
    """What the crowd needs when music starts at clip time c: "boss", "hot" (a crowd), "calm" (a real lull with nothing
    arriving within FORESEE_S s), or None (in between, or the recording does not say)."""
    ts = c + np.arange(-LULL_S, max(CROWD_S, FORESEE_S) + SPAN_STEP / 2, SPAN_STEP)
    near, boss, known = _ahead_k(m, ts)
    after = ts >= c - 1e-6
    if not known.all():
        return None
    w4 = after & (ts <= c + CROWD_S + 1e-6)
    if boss[w4].any():
        return "boss"
    if float(near[w4].mean()) >= HOT_NEAR:
        return "hot"
    before = ~after
    if near[before].max(initial=0.0) <= LULL_NEAR and not boss[before].any():
        n = int(round(HOT_HOLD_S / SPAN_STEP))
        fut = (near >= HOT_NEAR) & after & (ts <= c + FORESEE_S + 1e-6)
        held = np.convolve(fut.astype(np.float32), np.ones(n, np.float32))[n - 1:] >= n - 1e-3
        if held.any() or boss[after & (ts <= c + FORESEE_S + 1e-6)].any():
            return None                                   # enemies arrive as it plays: build, then drop (it fits)
        return "calm"
    return None


def _misfit(role: str, need) -> bool:
    return need is not None and ((need == "calm") == (role in UP_ROLES))


def ahead_flags(m: dict) -> list:
    """FLAGS_A for one moment:
      ahead_s    clip seconds until the playing song's own next part of the other kind (calm <-> intense) starts, when that
                 part won't fit the crowd as it arrives (AHEAD_NONE: none within HOT_S s)
      ahead_need what the crowd needs then (NEED)
      ran_into   the song itself crossed into the part playing within RAN_S s (the segment playing began before that part:
                 no move since) from a part of the other kind, and this part does not fit the crowd now
      ran_need   what the crowd needs now (NEED; -1 when ran_into is 0)
      hub, calm_song, crowd12: in a calm hub stretch; the playing song is a calm song; the crowd changed by 12+ in 4 s"""
    from . import conductor_net as CN, gpu_routes as GR
    from .decisions import TICK
    g, d = m["game"], int(CN.DEC / TICK)
    c12 = 0.0
    if len(g) > d:
        w = FT.near(m)[max(0, d - int(4.0 / TICK)):d + 1]
        c12 = float(w[-1] - w.min() >= CROWD_JUMP or w.max() - w[-1] >= CROWD_JUMP)
    out = [AHEAD_NONE, -1.0, 0.0, -1.0, float(hub_of(m)), float(calm_song(m["key"])), c12]
    st = GR.struct().get(m["key"])
    if st is None:
        return out
    p, rate = float(m["pdec"]), float(m["cur"].get("rate", 1.0) or 1.0)
    now = GR.role_at(st, p)
    up_now = now in UP_ROLES
    for s0, s1, role, _ in st["sec"]:
        if s0 <= p + 0.05 or role == "skip" or (role in UP_ROLES) == up_now:
            continue
        dt = (float(s0) - p) / rate
        if dt > HOT_S:
            break
        nd = need_at(m, CN.DEC + dt)
        if _misfit(role, nd):
            out[0], out[1] = float(dt), NEED[nd]
        break                                             # only the next part of the other kind
    cp = GR.part_at(st, p)
    if cp is not None and cp[2] != "skip":
        age = (p - float(cp[0])) / rate
        prev = GR.part_at(st, float(cp[0]) - 0.1)
        # the segment playing began before that part; or it runs from the strip's start (the strip holds only the last
        # 10 s: nothing changed in them) and the song has played longer than the part
        crossed = 0.0 <= age <= RAN_S and (float(m["cur"].get("at", p)) < float(cp[0]) - 0.3
                                           or float(m["cur"].get("t0", 1.0)) <= 0.05 and float(m.get("song_s", 0.0)) >= age)
        if crossed and prev is not None and prev[2] != "skip" and (prev[2] in UP_ROLES) != (cp[2] in UP_ROLES):
            if CN.boss_now(m):
                nd = "boss"
            else:
                w4 = FT.near(m)[max(0, d - int(CROWD_S / TICK)):d + 1]
                w10 = FT.near(m)[max(0, d - int(LULL_S / TICK)):d + 1]
                nd = "hot" if len(w4) and float(w4.mean()) >= HOT_NEAR else "calm" if len(w10) and float(w10.max()) <= LULL_NEAR else None
            if _misfit(cp[2], nd):
                out[2], out[3] = 1.0, NEED[nd]
    return out


# 2026-12-21 pass 25 (CONDUCTOR_FB_LOOP): FLAGS_L, the columns just before FLAGS_A (which stays last). Teachers only.
#   since_end  clip seconds since its last move was THROUGH (the end of the blend / remix, from the state's own runs: the
#              same record live and in training, state_in.fields); 999 = none in the strip, then "since move" counts
#   next_s     as ahead_s, and in the hub: seconds until the calm song's next part that is not explore / bridge
#   next_need  as ahead_need (the hub: calm)
#   own_calm_s the hub: seconds until the song itself reaches an explore / bridge part (999: not in the hub / never)
#   bar_l      the playing song's bar, s
FLAGS_L = ("since_end", "next_s", "next_need", "own_calm_s", "bar_l")


def loop_flags(m: dict, ahead=None) -> list:
    """FLAGS_L for one moment (ahead: its ahead_flags, if known already)."""
    from . import conductor_net as CN, gpu_routes as GR
    a = ahead_flags(m) if ahead is None else ahead
    ends = [CN.DEC - float(r[2]) for r in m.get("runs") or () if r[0] in ("blend", "remix", "rest") and float(r[1]) <= CN.DEC + 1e-6]
    out = [max(0.0, min(ends)) if ends else AHEAD_NONE, float(a[0]), float(a[1]), AHEAD_NONE, 2.0]
    st = GR.struct().get(m["key"])
    if st is None:
        return out
    p, rate = float(m["pdec"]), float(m["cur"].get("rate", 1.0) or 1.0)
    out[4] = LP.bar_of(st) / rate
    if a[4] > 0.5:                                          # the hub: only explore / bridge parts are right
        out[1], out[2] = AHEAD_NONE, -1.0
        if GR.role_at(st, p) in LP.CALM_ROLES:
            b = LP.next_other(st, p, False, hub=True)
            if b is not None and (b[0] - p) / rate <= HOT_S:
                out[1], out[2] = (b[0] - p) / rate, NEED["calm"]
        tc = LP.to_calm(st, p)
        out[3] = AHEAD_NONE if tc is None else tc / rate
    return out


def loop_part(F) -> np.ndarray:
    """The FLAGS_L columns of flag rows that carry them."""
    n = F.shape[1] - len(FLAGS_A)
    return F[:, n - len(FLAGS_L):n]


def loop_wanted(L, A):
    """One moment's (or every row's) loop_flags and ahead_flags: a misfit part starts within the window, or was run into."""
    L, A = np.asarray(L, np.float32), np.asarray(A, np.float32)
    return (L[..., 1] <= LP.window(L[..., 4])) | (A[..., 2] > 0.5)


def loop_fits_near(m: dict) -> bool:
    """The song's next part of the other kind starts within the window, whatever the crowd will need. Where loop_wanted says
    no, this is its matched opposite: the same look of the song, and playing on is right (2026-12-21: pass 24 jumped in half
    of these, the teachers in 4 %; only the misfit half had been drawn more often)."""
    from . import gpu_routes as GR
    st = GR.struct().get(m["key"])
    if st is None:
        return False
    p, rate = float(m["pdec"]), float(m["cur"].get("rate", 1.0) or 1.0)
    now = GR.role_at(st, p)
    n = LP.next_other(st, p, LP.hot(now), bool(m.get("hub")) and now in LP.CALM_ROLES)
    return n is not None and (n[0] - p) / rate <= LP.window(LP.bar_of(st) / rate)


def flags(m: dict) -> list:
    """What the game is doing at one moment (a made-up variant: its own game)."""
    from . import conductor_net as CN
    from .decisions import TICK
    g, d = m["game"], int(CN.DEC / TICK)
    boss = CN.boss_now(m)
    w = (FT.near(m) / 30.0 if FT.ON else g[:, 10])[max(0, d - int(4.0 / TICK)):d]
    horde = not boss and len(w) > 0 and float(w.mean()) * 30.0 >= 8.0
    ft_ = CL.flags(m) if FT.ON else []
    if ft_ and m.get("usual_release") is not None:            # (nn/known.py: nobody knows when; one of the usual times)
        ft_[FT.FLAGS.index("release_s")] = float(m["usual_release"])
    fight = not boss and not horde and (CN.fight_on(m) or bool(ft_) and ft_[4] > 0.5)   # (the player in a fight with a few: too)
    sh = CN.level_shift(m)
    kb = float(np.max(g[max(0, d - 5):d + 1, 12])) * 10.0 if len(g) > d else 0.0
    ln = (CN._meta().get(m["key"]) or {}).get("len", 1e9)
    out = [boss, horde, fight, CN.past_level(m, LULL_S) <= CN.LULL, sh >= CN.SURGE or kb >= 8.0, sh <= -CN.SURGE, CN.may_change(m),
           CN.song_due(m), m["pdec"] > ln - END_S, m.get("song_s", 0.0), CN.move_belongs(m), CN.part_ends(m)] + (list(open_moment(m)) if HELD2 else [held(m)] if ONE else [])
    out = out + ft_
    out = out + _extra_flags(m) if GOALS else out
    out = out + _rest_flags(m) if REST_SPAN else out
    if LOOP:
        af_ = ahead_flags(m)
        return out + loop_flags(m, af_) + af_
    return out + ahead_flags(m) if P24 else out                # 2026-12-20 pass 24: always the last columns


_WIDTHS = {len(FLAGS) + x * len(FLAGS_X) + r * len(FLAGS_R) + (a > 1) * len(FLAGS_L) + (a > 0) * len(FLAGS_A): (x, r, a)
           for x in (0, 1) for r in (0, 1) for a in (0, 1, 2)}      # a = 2: FLAGS_L and FLAGS_A (pass 25)
assert len(_WIDTHS) == 12, "flag list widths must tell the lists apart"


class _V:
    """Everything a point can ask about, as arrays: (n, 1) about the moment, (n, moves) about the moves."""
    def __init__(s, F, T):
        f = {k: F[:, i:i + 1] for i, k in enumerate(FLAGS)}
        s.boss, s.horde, s.fight, s.lull, s.up, s.down, s.may, s.ending = (f[k] > 0.5 for k in FLAGS[:7] + ("ending",))
        s.due, s.song_s = f["due"], f["song_s"]
        c = lambda n: T[..., C[n]] > 0.5
        s.change, s.inside, s.stems = c("song change"), c("in-song"), c("stems")
        s.music = s.change | s.inside
        s.lately = np.where(s.change, T[..., C["song played lately"]], 0.0)
        s.fresh = s.change & (s.lately < 0.1)
        s.keep = np.zeros_like(s.music)
        s.keep[:, 0] = True
        s.land = np.where(s.music, T[..., :6].argmax(-1), -1)
        s.land = np.where(T[..., :6].max(-1) > 0, s.land, np.where(s.music, 0, -1))
        s.now = T[:, :1, C["now explore"]:C["now explore"] + 6].argmax(-1)
        s.peak, s.at_peak = c("lands at peak"), c("at peak")[:, :1]
        s.to = {p: c("lands " + p) & s.music for p in PLACES}
        s.hot = c("now hot")[:, :1]
        s.has_calm = c("song has calm")[:, :1]
        s.starts, s.lands, s.bars = c("starts on bar"), c("lands on bar"), T[..., C["bars long"]] * 4
        s.left = T[..., C["music left"]] * 120
        s.since = T[:, :1, C["since move"]] * 40
        s.after = T[..., C["lands after"]] * 16
        s.h_hot, s.h_mid, s.h_calm, s.h_wrong = ((T[..., C[n_]] * HD.SPAN_S for n_ in HD.COLS) if HD.ON else
                                                 (np.zeros(s.music.shape, np.float32) for _ in range(4)))
        s.new_big = c("new song has horde+")
        s.calls, s.part_ends = f["calls"] > 0.5, f["part_ends"] > 0.5
        s.wrong = s.boss & ~s.at_peak | s.horde & (s.now < HORDE) | s.fight & (s.now < SKIRMISH)     # the part playing doesn't fit
        # 2026-12-14 user: the right intensity for the moment; from this song if it has it, from another only if it hasn't -
        # or when this one is near / past its length (0 until 45 s before it, 1 from there on)
        s.late = np.clip((s.due + 45.0) / 45.0, 0, 1)
        has = lambda n: T[:, :1, C[n]] > 0.5
        s.calm_now = s.lull & ~s.boss & ~s.horde & ~s.fight
        s.need = s.boss | s.horde | s.fight | s.calm_now
        s.right = s.music & np.where(s.boss, s.peak, np.where(s.horde, s.land >= HORDE, np.where(s.fight, s.land >= SKIRMISH,
                                     np.where(s.calm_now, s.land < SKIRMISH, True))))
        s.has = np.where(s.boss, has("song has peak"), np.where(s.horde, has("song has horde+"),
                np.where(s.fight, has("song has skirmish+"), np.where(s.calm_now & (s.song_s >= 45), s.has_calm, True))))
        s.in_win = s.inside * (1.0 - 0.6 * s.late)            # what the right part is worth from this song / from another one
        s.swap = s.change * np.where(s.has, s.late, 1.0)
        hi = T[:, :1, C["intense part in"]]
        s.hot_in = np.where(hi > 0, (1.0 - hi) * HOT_S, 1e9)  # seconds until the song itself turns intense
        ci = T[:, :1, C["calm part in"]]
        s.calm_in = np.where(ci > 0, (1.0 - ci) * HOT_S, 1e9) # seconds until the song itself turns calm
        s.fight_on = s.boss | s.horde | s.fight
        s.reason = s.up | s.down | s.calls | s.part_ends | s.ending | s.wrong | (s.late > 0.25) | (s.since >= 35) | (s.hot_in <= 20) | (s.calm_in <= 20) & s.fight_on
        s.idle = s.keep | s.stems                        # the music itself goes on as it is
        # 2026-12-14 event tiers (nn/tiers.py): the moment to answer now, and the quick moves
        s.layer, s.insert = c("layer"), c("insert")
        s.mout, s.clash, s.rest = c("stems melody out"), c("stems clash"), c("music out")
        s.accent = s.layer | s.insert
        mc = lambda n: T[:, :1, C[n]] > 0.5
        s.m_major, s.m_medium, s.m_minor = mc("moment major"), mc("moment medium"), mc("moment minor")
        s.m_any = s.m_major | s.m_medium | s.m_minor
        s.since_acc = T[:, :1, C["since accent"]] * 120
        s.g = {g: mc("moment " + g) for g in ("big", "hurt", "blast", "elites", "coming", "cleared", "small")}
        s.lk = {k: c("layer " + k) for k in ("hit", "big hit", "fill", "riser", "hook", "stinger")}
        il = np.where(s.insert, T[..., :6].argmax(-1), -1)
        s.ins_hot, s.ins_calm = s.insert & (il >= SKIRMISH), s.insert & (il >= 0) & (il < SKIRMISH)
        g, k = s.g, s.lk
        s.quiet = ~s.boss & ~s.horde & ~s.fight & ~s.up & ~s.g["coming"] & ~s.g["big"]
        s.fits = (g["coming"] & k["riser"] | g["elites"] & (k["fill"] | k["hit"]) | g["big"] & (k["big hit"] | s.ins_hot)
                  | g["blast"] & (k["big hit"] | k["hit"]) | g["hurt"] & (k["big hit"] | k["stinger"] | s.ins_calm)
                  | g["cleared"] & (s.ins_calm | k["hook"]) | g["small"] & (k["hit"] | k["hook"]))
        # 2026-12-19 (CONDUCTOR_GOALS_1219): the extra flags, when the moments were flagged with them
        # ... the flag widths are 12, 16 (+ FLAGS_X), 18 (+ FLAGS_R) or 22 (+ both): each list is known by the width
        # 2026-12-20: + FLAGS_A (pass 24), always last: 12 + 4x + 6r + 7a, every one of the 8 widths is different
        nb_, nx_, nr_, na_ = len(FLAGS), len(FLAGS_X), len(FLAGS_R), len(FLAGS_A)
        wx_, wr_, wa_ = _WIDTHS.get(F.shape[1], (0, 0, 0))
        s.goals, s.rest_span, s.p24, s.loop = bool(wx_), bool(wr_), bool(wa_), wa_ == 2 and LOOP
        if s.goals:
            x = {k: F[:, len(FLAGS) + i:len(FLAGS) + i + 1] for i, k in enumerate(FLAGS_X)}
            s.bar_s = np.where(x["bar_s"] > 0, x["bar_s"], 2.0)
            s.crowd8, s.bigger, s.foreseen = x["crowd8"] > 0.5, x["bigger"] > 0.5, (x["foreseen"] > 0.5) & ~s.fight_on & ~s.boss
        else:
            z_ = np.zeros_like(s.boss)
            s.bar_s, s.crowd8, s.bigger, s.foreseen = np.full(s.boss.shape, 2.0, np.float32), z_, z_, z_
        s.first = s.m_major & g["big"] & ~s.boss            # the first horde after a calm stretch, now
        s.fh = s.first | s.foreseen                          # ... or foreseen: build, then drop
        s.in_bar = s.after <= s.bar_s + NEXT_BAR_TOL         # heard by the next bar line, however long the bar
        s.short_remix = s.stems & ~s.rest & (s.bars <= 2.0) & s.starts & s.lands
        s.long_down = s.stems & ~s.rest & (s.bars > 2.0)
        s.answer_ok = (s.since_acc >= PILE_S) | s.bigger    # pile-up: a second answer within 8 s only to a bigger moment
        s.build_move = k["riser"] | s.insert & (il == 2) | s.inside & (s.land == 2)
        s.drop_move = s.music & (s.land >= HORDE) & s.in_bar | k["big hit"] | s.ins_hot
        # 2026-12-19 (CONDUCTOR_FB_REST_SPAN): what the bars a music-out move covers hold; the music-back move
        s.back = c("music back") if "music back" in C else np.zeros_like(s.music)
        if s.rest_span:
            R = F[:, nb_ + (nx_ if s.goals else 0):nb_ + (nx_ if s.goals else 0) + nr_]
            s.rest_hot = np.take_along_axis(R[:, :3], np.clip(np.cumsum(s.rest, 1) - 1, 0, 2), 1) * s.rest   # the k-th rest row: its bars
            s.resting, s.run_hot, s.arrive_s = R[:, 3:4] > 0.5, R[:, 4:5], R[:, 5:6]
        else:
            s.rest_hot = np.zeros(s.music.shape, np.float32)
            s.resting, s.run_hot = np.zeros_like(s.boss), np.zeros(s.boss.shape, np.float32)
            s.arrive_s = np.full(s.boss.shape, 999.0, np.float32)
        s.soon = s.arrive_s <= 2.0 * s.bar_s                 # enemies arrive within 2 bars
        # 2026-12-20 pass 24 (FLAGS_A): change before the song does, ran into a misfit part, the hub, crowd +/-12
        if s.p24:
            A_ = F[:, F.shape[1] - na_:]
            s.ahead_s, s.ahead_need = A_[:, 0:1], A_[:, 1:2]
            s.ran_into, s.ran_need = A_[:, 2:3] > 0.5, A_[:, 3:4]
            s.hub, s.calm_song, s.crowd12 = A_[:, 4:5] > 0.5, A_[:, 5:6] > 0.5, A_[:, 6:7] > 0.5
        else:
            z_ = np.zeros_like(s.boss)
            s.ahead_s, s.ahead_need = np.full(s.boss.shape, AHEAD_NONE, np.float32), np.full(s.boss.shape, -1.0, np.float32)
            s.ran_into, s.ran_need, s.hub, s.calm_song, s.crowd12 = z_, np.full(s.boss.shape, -1.0, np.float32), z_, z_, z_
        if s.loop:                                           # pass 25: the same, hub-aware
            L_ = loop_part(F)
            s.ahead_s, s.ahead_need = L_[:, 1:2], L_[:, 2:3]
        s.ahead = s.ahead_s <= HOT_S
        s.calm_land = s.music & (s.land >= 0) & (s.land < SKIRMISH)
        fit_for = lambda need: np.where(need >= 1.5, s.music & s.peak, np.where(need >= 0.5, s.music & (s.land >= HORDE), s.calm_land))
        s.ahead_fit = s.ahead & fit_for(s.ahead_need)        # a move that lands on music that fits the crowd as the part arrives
        s.ran_fit = s.ran_into & fit_for(s.ran_need)         # ... that fits the crowd now
        has_fit = lambda need: np.where(need >= 1.5, has("song has peak"), np.where(need >= 0.5, has("song has horde+"), has("song has calm")))
        s.ahead_has, s.ran_has = has_fit(s.ahead_need), has_fit(s.ran_need)
        s.misfit_now = s.wrong | s.calm_now & (s.now >= SKIRMISH)   # the part playing doesn't fit (G7), either way
        # "the song's position only moves to keep the intensity, or to change it" (2026-12-20 user)
        calm_to = T[..., C["lands in a calm song"]] > 0.5 if "lands in a calm song" in C else np.zeros_like(s.music)
        s.calm_target = np.where(s.change, calm_to, s.calm_song)   # the song a move lands in is a calm song
        s.hub_ok = s.music & (s.land >= 0) & (s.land < 2) & s.calm_target   # in the hub: a calm part (explore / bridge) of a calm song
        s.hub_bad_now = ~s.calm_song | (s.now >= 2)          # the hub, and the song or the part playing is not calm
        s.hub_leave = s.hub & ~s.calm_song                   # in the hub on a song that isn't calm: it should be left
        # (in the hub, music that isn't calm is a reason to move too)
        s.int_reason = s.misfit_now | s.ahead | s.ran_into | s.m_major | s.ending | s.hub & s.hub_bad_now
        if s.loop:
            s._loops(L_, T, has)
        if ONE:                                              # already answered (a build that plays still gets its drop)
            s.held = (f["held"] > 0.5) & ~(s.m_major & (s.now == 2))
            s.second = s.accent | s.stems & ~s.rest | s.music & ~(s.needed if s.loop else s.right & s.misfit_now) & ~s.wrong \
                & ~s.ran_into & ~s.ending & (s.late <= 0.25)  # a second answer: any move the music itself does not ask for
        if HELD2:
            s.since_acc = np.where(s.held, 0.0, np.maximum(s.since_acc, PILE_S))   # (the points' own "8 s since a hit" = held)
            s.answer_ok = ~s.held
            if T.shape[-1] != N + N_EXTRA:
                raise ValueError("CONDUCTOR_FB_HELD2: the moves' table needs heard_table() behind it")
            s.heard_in = T[..., N]                            # when each move is first heard
            s.fill = T[..., N + 1] > 0.5 if FILL else np.zeros_like(s.music)
            due = np.where(s.build_move | (s.now == 2) & s.drop_move, f["due_build"], f["due_in"])
            s.open = f["due_build"] > NO_DUE
            s.on_time = s.open & (s.heard_in <= due + NEXT_BAR_TOL) | s.m_major & (s.now == 2) & s.drop_move   # (a build's drop)
        if FT.ON:
            CL.view(s, f, T, N + 1 + FILL)

    def _loops(s, L_, T, has):
        """2026-12-21 pass 25: which moves stay at the same intensity, which of them are needed (docs/goals.md "Staying at the
        same intensity"), and what else is a right move here."""
        s.bar_l, s.win = L_[:, 4:5], LP.window(L_[:, 4:5])
        s.since_end = np.minimum(s.since, L_[:, 0:1])
        s.same = stays_same_v(s.inside, s.land, s.now, s.boss | (s.ahead_need >= 1.5), s.peak, s.at_peak)
        s.left_same = T[..., C["fits on for"]] * LP.LEFT_S if "fits on for" in C else np.full(s.music.shape, AHEAD_NONE, np.float32)
        s.need_now = s.ahead & (s.ahead_s <= s.win)          # a part that doesn't fit starts within the window
        s.hub_wait = s.hub & s.calm_song & (s.now >= 2) & (L_[:, 3:4] <= s.win)   # the calm song gets to its own calm part by then
        s.hub_bad_now = s.hub_bad_now & ~s.hub_wait
        # (a song with no horde part is changed as a horde is on or coming: its skirmish part again never fits, 2026-12-21 user)
        s.ahead_fit = s.ahead_fit & (~s.hub | s.hub_ok)
        s.in_time = s.after <= s.ahead_s + LP.LAND_TOL
        s.too_early = s.after < s.ahead_s - LP.early(s.bar_l)
        s.short = s.bars <= LP.MAX_BARS + 0.1
        if HD.ON:                                            # any length, if nothing else is heard on the way; its end may
            s.short = s.h_wrong <= HD.TOL_S                  # run past the song's own change under the new part
            s.in_time = s.in_time | s.same & s.short
        s.loop_ok = s.need_now & s.same & s.ahead_fit & s.in_time & ~s.too_early & s.short
        s.to_calm = s.hub & s.hub_bad_now & s.hub_ok         # the hub, the wrong part playing: onto a calm one
        # what can ask for a move that stays at the same intensity: nothing else can
        # (a skirmish part again is never the answer to a horde or a boss)
        s.same_why = s.need_now & ~((s.ahead_need >= 0.5) & (s.land == SKIRMISH)) | s.wrong & s.right | s.ending & (s.left >= 45) | s.to_calm
        s.needless = s.same & ~s.same_why
        s.swap_far = s.ahead & ~s.need_now & (~s.ahead_has | (s.late > 0))    # only another song can help: it needs its long blend
        s.needed = s.loop_ok | s.ran_fit | s.to_calm | s.right & s.misfit_now | s.change & s.ahead_fit & s.in_time & (s.need_now | s.swap_far)
        s.int_reason = np.where(s.same, s.same_why, s.misfit_now | s.ahead & (s.ahead_need >= 1.5) | s.ran_into | s.m_major | s.ending
                                | s.hub & s.hub_bad_now)


def stays_same_v(inside, land, now, boss, peak, at_peak):
    """In-song moves that keep the intensity playing (calm: explore / bridge / build; intense: skirmish / horde / peak).
    Onto a peak from below one, with a boss, is a change of intensity."""
    return inside & (land >= 0) & ((land >= SKIRMISH) == (now >= SKIRMISH)) & ~(boss & peak & ~at_peak)


def stays_same(T) -> np.ndarray:
    """stays_same_v from table rows alone (n, moves, cols); no boss known, so a landing on a peak from below one never counts."""
    c = lambda n: T[..., C[n]] > 0.5
    land = np.where(T[..., :6].max(-1) > 0, T[..., :6].argmax(-1), -1)
    now = T[:, :1, C["now explore"]:C["now explore"] + 6].argmax(-1)
    return stays_same_v(c("in-song"), land, now, np.ones_like(now, bool), c("lands at peak"), c("at peak")[:, :1])


# name, what the user said; fn(v) -> (when it applies (n, 1), wins, loses), weights. Wins / loses are yes / no or 0..1 (how much);
# the exam counts from 0.5 up. Weight 0: only examined, learned elsewhere.
POINTS = [
    ("horde needs horde / peak parts", "2026-12-13: skirmish parts 'absolutely should not be used for hordes or fights'; such a song may be left",
     lambda v: (v.horde, v.right * (v.in_win + v.swap) * (v.now < HORDE), v.music & (v.land < HORDE) | v.idle & (v.now < HORDE)), 2.0, 2.0),
    ("boss gets a peak, all stems in", "2026-12-12: 'not moving to the boss music or peak part when the boss shows up'",
     lambda v: (v.boss, v.right * (v.in_win + v.swap) * ~v.at_peak, v.music & ~v.peak | v.stems | v.keep & ~v.at_peak), 2.5, 4.0),   # 2026-12-15: lose 2.5 -> 4, pass 17 took the melody out at a boss
    ("a fight never lands on a calm part", "2026-12-12: builds and loops 'during lulls, not during the height of a fight'",
     lambda v: (v.fight, v.right * (v.in_win + v.swap) * (v.now < SKIRMISH), v.music & (v.land < SKIRMISH)), 1.5, 1.5),
    ("never from a peak straight to calm", "2026-12-13: 'you want to go from a peak to a bridge or a breakdown'",
     lambda v: (v.hot & ~v.boss & ~v.horde, v.down & v.to["bridge"], v.to["calm"]), 1.5, 2.0),
    ("moves and ducks follow the bar", "2026-12-13: no ducking 'when it's not within the span of a bar'",
     lambda v: (np.ones_like(v.boss), np.zeros_like(v.music), v.stems & (~v.starts | ~v.lands | (v.bars < 0.9)) |
                v.music & ~v.starts | v.inside & ~v.lands), 0.0, 1.5),
    ("another song only when this one has nothing that fits, or is due", "2026-12-14: 'if it can switch within the same song ... it "
     "should get rewarded more than swapping to another song. Unless the current song has nothing that's the right intensity'; "
     "2026-12-10: one song plays about its own length; 2026-12-15: 'the song should not outstay its original length ... but it's "
     "too short still' (pass 16 left 4 of 12 songs at 35-70 % of their length)",
     lambda v: (v.has & (v.late < 1), np.zeros_like(v.music), v.change * (1.0 - v.late) * np.where(v.ending, 0.6, 1.0)), 0.0, 6.0),
    ("a lull gets calm music", "2026-12-12: a song without the music type the situation needs may be left",
     lambda v: (v.lull & (v.song_s >= 45) & ~v.has_calm & ~v.boss, v.change & (v.land < SKIRMISH), np.zeros_like(v.music)), 1.5, 0.0),
    ("no flurry of moves", "2026-12-11: 'the volume adjustments are nuts'; 2026-12-12: 'very sudden'",
     lambda v: ((v.since < 8) & ~v.wrong & ~v.ending, v.keep, v.music | v.stems), 1.0, 3.0),
    ("leaves the music alone without a reason", "2026-12-13: with the threshold and the cooldown gone it moved at 96 % of decisions; "
     "a reason = the crowd changes, a part ends, the part doesn't fit, the song is due", lambda v: (~v.reason, v.keep, v.music | v.stems), 1.0, 3.0),
    ("the music never runs out", "leave the end of a song in time", lambda v: (v.ending, v.music & (v.left >= 45), v.idle), 2.0, 3.0),
    ("the whole playlist gets played: a song not heard lately over one played again and again", "2026-12-14: 'I feel like half "
     "the songs from my playlists do not play' (today 78 song starts: half went to 12 of 50 songs, 14 never played) - "
     "user: yes, train it",
     # 2026-12-15: only when a new song is due anyway (or this one has nothing that fits) - never a reason to leave early
     lambda v: (v.fresh.any(-1, keepdims=True) & (v.lately > 0.1).any(-1, keepdims=True) & ((v.late > 0) | ~v.has),
                v.fresh & v.right, v.lately), 1.2, 3.0),   # 2026-12-15 audit: the live "never one of the last 10" filter is gone
    ("a song near or past its length is left", "2026-12-14: 'near to or exceeded the maximum length ... it should be rewarded more for "
     "changing songs to hit the appropriate level, because otherwise it would overstay'",
     lambda v: (v.late > 0, v.change * v.right * v.late, np.maximum(v.change & ~v.right, ~v.change * np.clip(v.due / 45.0, 0, 1))), 3.0, 2.5),
    ("with enemies around, a new song has a horde part", "2026-12-14: pass 14 went to songs without one and had to leave them again after "
     "6-17 s; 2026-12-13: songs that only have skirmish parts 'absolutely should not be used for hordes or fights'",
     lambda v: (v.boss | v.horde | v.fight | v.up, np.zeros_like(v.music), v.change & ~v.new_big), 0.0, 1.5),
    ("a major moment gets a real move", "2026-12-14: first horde after calm, horde cleared back to calm, a boss: 'they are the ones that can "
     "use longer blends or changing songs and anything else'", lambda v: (v.m_major, v.music, v.idle), 1.5, 1.5),
    ("a medium moment gets a quick insert or layer", "2026-12-14: grabbed, mutant charge, burster, down, elites, new special - within "
     "2 s, a short insert or a layer, not a long blend or a song change",
     # 2026-12-16 user: deep in a horde 'sometimes it's not even moves it's just remix' - a short stem remix or a short
     # in-song move answers it as well as a layer does
     lambda v: (v.m_medium & (v.since_acc >= 8), v.accent & (v.after <= 2.5) | v.stems & ~v.rest & (v.bars <= 2.0) & v.fight_on
                | v.inside & (v.bars <= 1.0) & (v.after <= 4.0),
                (v.change | v.music & (v.after > 6)) & ~v.wrong | v.keep), 2.0, 1.5),
    ("a minor moment: no hit of its own, never a song change", "2026-12-14: 'it doesn't need to happen every second or 2 seconds. "
     "It needs to be not too verbose'; 2026-12-15: 'it shouldn't happen every moment but just moments big enough' (pass 16 hit every "
     "2.4 s: a third with no moment, a third on minor ones)",
     lambda v: (v.m_minor & ~v.m_medium & ~v.m_major, v.keep | v.stems,
                (v.change | v.inside & (v.after > 6)) & ~v.wrong & (v.late < 0.5) | v.accent), 1.0, 3.0),
    ("no layers or inserts without a moment", "2026-12-14: not too verbose; 2026-12-15: pass 16 still hit with no moment ~4 times a minute",
     lambda v: (~v.m_any, np.zeros_like(v.music), v.accent), 0.0, 5.0),
    ("a fight gets a fast move, not a long blend", "2026-12-15 user on the 19:58 mission: 'it not reacting at all quick enough "
     "to gameplay ... when it does, it just sounds like it's tripping over itself'. 8-bar AI blends (~14 s) kept the net busy "
     "while the fight changed under it; in a fight or when a crowd arrives the move lands within 2 bars",
     # 2026-12-16 user: short changes are for deep in the horde and in-song only; song changes are the larger change (next point)
     lambda v: (v.fight_on | v.up, v.inside & v.right & (v.bars <= 2.0), v.inside & (v.bars >= 3.5)), 2.0, 3.0),
    ("a larger change gets a long blend", "2026-12-16 user: 'long transitions are fine ... we do long ones always when doing "
     "larger changes like song changes or going from high intensity to slow' - never a punch or a 1-bar fade there",
     lambda v: (np.ones_like(v.boss), (v.change | v.inside & v.hot & (v.land >= 0) & (v.land < SKIRMISH)) & (v.bars >= 2.0),
                (v.change | v.inside & v.hot & (v.land >= 0) & (v.land < SKIRMISH)) & (v.bars < 1.5)), 1.5, 3.0),
    ("deep in a horde it stays in the song", "2026-12-16 user: 'when you're deep in the horde and it needs to react it's "
     "in-song only' - no song change with a horde or a boss on, unless the song is at its end or has no part for it",
     lambda v: ((v.horde | v.boss) & v.has & ~v.ending, v.inside & v.right & (v.bars <= 2.0) | v.stems & ~v.rest & (v.bars <= 2.0) & v.m_any,
                v.change * (1.0 - v.late)), 1.0, 4.0),
    ("no remix without a genuine moment", "2026-12-16 user: 'we don't want the remix to destroy the song ... react to meaningful "
     "events which are sparse enough'; 2026-12-15: the constant stem riding 'sounds like filtering' - a stem move answers a "
     "moment (or a cleared crowd), and between moments the song plays whole",
     lambda v: (~v.m_any, v.keep, v.stems & ~v.rest), 0.5, 4.0),
    ("no layer on top of the last one", "2026-12-14: never within 8 s of another answer; 2026-12-15: 'we're getting hits way too "
     "often' - pass 17 live hit 8.8 times a minute, over half of them the same moment again 2 s later (its keep score fell to -6 "
     "whenever a moment was fresh, so a second hit won). One answer per moment: after it, the music just plays",
     lambda v: (v.since_acc < 8, v.keep | v.stems, v.accent), 2.0, 6.0),
    ("the right piece for the moment", "2026-12-14: riser when a crowd is coming, a fill for elites, big hits for a crowd or a blast, a "
     "breakdown when grabbed or cleared; 2026-12-15 audit: these were reflex.py's hand-written answers (crowd -> big hit, "
     "coming -> riser, grabbed/down -> thin out or stinger, cleared -> bridge) - now only rewards, and a wrong piece loses",
     lambda v: (v.m_any, v.fits, v.accent & ~v.fits), 1.5, 1.0),
    ("a cleared crowd gets a breather: melody out, drums and bass carry on", "2026-12-03 micro-lulls ('react to the micro "
     "moments' in a horde), an app rule until the 2026-12-15 audit: you cut the crowd down and the next wave isn't close yet "
     "-> the melody goes, the rhythm carries on; never when the next wave is already coming",
     lambda v: (v.g["cleared"] & ~v.boss, v.stems & v.mout & ~v.g["coming"], v.stems & v.mout & (v.g["coming"] | v.horde)), 1.5, 1.5),
    ("a long calm stretch with nobody near may rest", "2026-12-01 user: 'it's relentless' - the game's own score is silent half "
     "a mission; the app's silent rests (a rule until the 2026-12-15 audit) are now the net's 'music out' move: right in a calm "
     "lull with nothing coming, wrong whenever there's a fight, a crowd, a boss or a big moment",
     lambda v: (v.rest.any(-1, keepdims=True), v.rest & v.lull & v.quiet & ~v.m_any,
                v.rest & (v.fight_on | v.up | v.m_major | v.m_medium | ~v.lull)), 1.0, 4.0),
    ("no stem cut where the song drops that part itself", "2026-12-12 user: 'no cut where the song is ducking its own stems' "
     "(stem_room), a live override until the 2026-12-15 audit", lambda v: (v.stems, np.zeros_like(v.music), v.stems & v.clash), 0.0, 3.0),
    ("a calm stretch doesn't run into the song's intense part", "2026-12-14: 'the song will transition into a part which is not calm ... "
     "you end up with like a bar worth of not calm music and then just blending back to calm. It should anticipate ... and change before "
     "it, or seamlessly loop'", lambda v: (v.quiet & (v.hot_in <= 20), v.music & (v.land >= 0) & (v.land < SKIRMISH) & (v.after <= v.hot_in),
                                          np.maximum((v.idle | v.accent) & (v.hot_in <= 12), v.music & ((v.after > v.hot_in) | (v.land >= SKIRMISH)))), 3.5, 4.0),
    ("a fight doesn't run into the song's calm part", "2026-12-15 user: 'I'm sure this is the same for the horde parts going to calm "
     "when they should stay in the horde' - with a fight on, leave for an intense part (this song's or another's) before the calm one",
     lambda v: (v.fight_on & (v.calm_in <= 20), v.right & v.music & (v.land >= SKIRMISH) & (v.after <= v.calm_in),
                np.maximum((v.idle | v.accent) & (v.calm_in <= 12), v.music & ((v.after > v.calm_in) | (v.land < SKIRMISH)))), 3.5, 4.0),
    ("gets there soon", "2026-12-14: 'how come we're not reacting within 2 seconds' - most blends only land after 9-16 s and nothing "
     "else can start until then", lambda v: (v.wrong | v.up, np.zeros_like(v.music), v.music * np.clip((v.after - 6.0) / 10.0, 0, 1)), 0.0, 1.0),
]


# 2026-12-19 user interview (docs/goals.md "How conflicts are settled"): the points as the goals now read. CONDUCTOR_GOALS_1219=1
# only (training). Same names where a point changes (micro runs' CONDUCTOR_FB_X and the stake list still find them), new ones
# appended. Each change says which decision it carries out.
_CHANGED_1219 = {
    # crowd +/-8 is a medium moment; answered by the next bar line (not 2 s); a short bar-locked remix answers it anywhere;
    # pile-ups: a second answer within 8 s only to a bigger moment
    "a medium moment gets a quick insert or layer": lambda v: (
        (v.m_medium | v.crowd8) & v.answer_ok,
        v.accent & v.in_bar | v.short_remix | v.inside & (v.bars <= 1.0) & (v.after <= np.maximum(4.0, v.bar_s + NEXT_BAR_TOL)),
        (v.change | v.music & (v.after > 6)) & ~v.wrong | v.keep),
    "a major moment gets a real move": lambda v: (v.m_major & v.answer_ok, v.music | v.drop_move, v.idle & ~v.drop_move),
    # build, then drop: the first horde after calm (or one foreseen) is not "a fight" asking for a fast move ...
    "a fight gets a fast move, not a long blend": lambda v: (
        (v.fight_on | v.up) & ~v.fh, v.inside & v.right & (v.bars <= 2.0), v.inside & (v.bars >= 3.5)),
    # ... nor "a larger change" asking for a long blend: the drop may be quick
    "a larger change gets a long blend": lambda v: (
        ~v.fh, (v.change | v.inside & v.hot & (v.land >= 0) & (v.land < SKIRMISH)) & (v.bars >= 2.0),
        (v.change | v.inside & v.hot & (v.land >= 0) & (v.land < SKIRMISH)) & (v.bars < 1.5)),
    # one answer per moment: a second within 8 s loses (a remix too) unless its moment is bigger
    "no layer on top of the last one": lambda v: (
        (v.since_acc < PILE_S) & ~v.bigger, v.keep, v.accent | v.stems & ~v.rest),
    # a crowd +/-8 is a genuine moment for a remix
    "no remix without a genuine moment": lambda v: (~(v.m_any | v.crowd8), v.keep, v.stems & ~v.rest),
    # melody out for 2 bars or less is a remix, not "calm in a crowd"; longer still loses
    "a cleared crowd gets a breather: melody out, drums and bass carry on": lambda v: (
        v.g["cleared"] & ~v.boss, v.stems & v.mout & ~v.g["coming"], v.stems & v.mout & (v.g["coming"] | v.horde) & (v.bars > 2.0)),
    # boss: short remixes at boss intensity are allowed; never calm, never longer than 2 bars down, never off the bar
    "boss gets a peak, all stems in": lambda v: (
        v.boss, v.right * (v.in_win + v.swap) * ~v.at_peak,
        v.music & ~v.peak | v.stems & (v.rest | (v.bars > 2.0) | ~v.starts | ~v.lands) | v.keep & ~v.at_peak | v.ins_calm),
    "deep in a horde it stays in the song": lambda v: (
        (v.horde | v.boss) & v.has & ~v.ending,
        v.inside & v.right & (v.bars <= 2.0) | v.short_remix & (v.m_any | v.crowd8), v.change * (1.0 - v.late)),
    # a build for a foreseen horde lands later on purpose
    "gets there soon": lambda v: ((v.wrong | v.up) & ~v.foreseen, np.zeros_like(v.music),
                                  v.music * np.clip((v.after - 6.0) / 10.0, 0, 1)),
}
_NEW_1219 = [
    ("a first horde after calm: build, then drop", "2026-12-19 user: 'build, then drop'; unforeseen: 'straight to a drop' - start "
     "the build as the horde is foreseen so the drop lands as it hits; if it wasn't seen coming, an intense part on the next bar",
     lambda v: (v.foreseen | v.first,
                np.where(v.first, v.drop_move, v.build_move),
                np.where(v.first, v.idle & ~v.drop_move | v.music & (v.land >= 0) & (v.land < SKIRMISH) | v.music & ~v.in_bar & (v.after > 4.0),
                         v.music & (v.land >= 0) & (v.land < 2))), 2.0, 2.0),
    ("a crowd +/-8 gets a short remix", "2026-12-19 user: a crowd growing or shrinking by 8+ is a moment; 'remix is a good answer' - "
     "anything may go down (melody out in a crowd too) for up to 2 bars, on the bar; longer turn-downs in a crowd lose",
     lambda v: (v.crowd8 & ~v.boss & v.answer_ok, v.short_remix | v.accent & v.in_bar,
                v.long_down | v.stems & ~v.rest & (~v.starts | ~v.lands)), 1.5, 2.0),
    ("a boss may remix briefly, at boss intensity", "2026-12-19 user: 'hits/risers on top, remixing in drops and builds and "
     "supplementing with drops in the stems to make those blends work' - never calm, never longer than 2 bars down",
     lambda v: (v.boss & (v.m_major | v.m_medium | v.crowd8) & v.answer_ok,
                v.lk["hit"] | v.lk["big hit"] | v.lk["riser"] | v.ins_hot | v.short_remix & ~v.mout,
                v.ins_calm | v.long_down | v.rest | v.stems & v.mout & (v.bars > 2.0)), 1.0, 3.0),
]
POINTS_1219 = [(nm, why, _CHANGED_1219.get(nm, fn), w, l) for nm, why, fn, w, l in POINTS] + _NEW_1219


# 2026-12-19 (plan B1 / B2, user decision 1: "long silence is fine in a real lull, as long as it stays a lull. The music
# must come back when enemies arrive"). CONDUCTOR_FB_REST_SPAN=1 only (training); laid over whichever list is in force.
_CHANGED_REST = {
    # a rest wins only when none of its bars is hot; a hot bar costs half the loss at once and the rest in proportion.
    # A rest that starts wrong (a fight, a crowd, a moment, no lull) loses as before.
    "a long calm stretch with nobody near may rest": lambda v: (
        v.rest.any(-1, keepdims=True), v.rest & v.lull & v.quiet & ~v.m_any & (v.rest_hot == 0),
        v.rest * np.where(v.fight_on | v.up | v.m_major | v.m_medium | ~v.lull, 1.0,
                          np.where(v.rest_hot > 0, 0.5 + 0.5 * v.rest_hot, 0.0))),
}
_NEW_REST = [
    ("the music comes back when enemies arrive", "2026-12-19 user: 'long silence is fine in a real lull, as long as it stays a "
     "lull. The music must come back when enemies arrive' - while its music-out move runs: music back on the next bar wins "
     "as enemies arrive within 2 bars, staying out wins while the rest of it stays a lull; staying out as they arrive "
     "loses, and so (half) does breaking a silence that would have stayed a lull",
     lambda v: (v.resting, v.back & v.soon | v.keep & (v.run_hot == 0) & ~v.soon,
                np.maximum((v.keep & v.soon) * 1.0, (v.back & ~v.soon & (v.run_hot == 0)) * 0.5)), 2.0, 3.0),
    ("no silence into a crowd", "2026-12-19 (examined only, weight 0; learned through the two points above): how often it "
     "starts a music-out move over a bar with a crowd in it, or stays out while one is on its way into the silence",
     lambda v: (v.rest.any(-1, keepdims=True) | v.resting, np.zeros_like(v.music),
                v.rest & (v.rest_hot > 0) | v.keep & v.resting & (v.run_hot > 0)), 0.0,
     # 2026-12-20 pass 22 r1: on the net's own rollouts the teachers still stayed silent into a crowd 66 times (the exam's
     # zero line) and no weight could move it, being 0 here; CONDUCTOR_FB_CROWD_L gives it a loss (default 0 = as before)
     float(os.environ.get("CONDUCTOR_FB_CROWD_L", "0") or 0)),
]
# ── 2026-12-20 pass 24 (docs/goals.md "Change before the song does", "Move size by situation" 2026-12-20, "Hub") ──────
# Laid over whichever list is in force, only when the moments carry FLAGS_A and the point's own switch is on.
RAN_WIN = 0.25                   # a jump away after running into a misfit part wins this share of what moving in time wins


def _ahead_point(sel):
    """'Change before the song does': at moments `sel` picks, the song's own next part won't fit the crowd as it
    arrives. Wins: a move that lands on fitting music before that part starts - another part of this song or a loop of
    the one playing (in-song), another song only if this one has nothing that fits (or is due). Loses: letting the song
    run on (keep, a remix, a layer / insert; music out in a lull is neither), more the nearer the part is (0 at HOT_S s,
    1 at the line), and any move that lands after the line or on music that doesn't fit."""
    def fn(v):
        when = sel(v) & v.ahead
        in_time = v.after <= v.ahead_s
        near = np.clip((HOT_S - v.ahead_s) / HOT_S, 0.0, 1.0)
        win = np.maximum((v.ahead_fit & in_time & v.inside) * 1.0,
                         (v.ahead_fit & in_time & v.change) * np.where(v.ahead_has, v.late, 1.0))
        stay = (v.idle & ~(v.rest & (v.ahead_need < 0.5)) | v.accent) * near
        lose = np.maximum(stay, (v.music & (~in_time | ~v.ahead_fit)) * 1.0)
        return when, win, lose
    return fn


_CHANGED_AHEAD = {          # CONDUCTOR_FB_AHEAD: the two "doesn't run into" points, judged by the crowd when the part arrives
    "a calm stretch doesn't run into the song's intense part": _ahead_point(lambda v: v.ahead_need < 0.5),
    "a fight doesn't run into the song's calm part": _ahead_point(lambda v: v.ahead_need >= 0.5),
    # a move made because the song is about to run into (or ran into) a misfit part is not a flurry
    "no flurry of moves": lambda v: ((v.since < 8) & ~v.wrong & ~v.ending & ~v.ahead & ~v.ran_into, v.keep, v.music | v.stems),
    # (2026-12-21: music that isn't calm in the hub is a reason too - this point called every right hub move "no reason")
    "leaves the music alone without a reason": lambda v: (~(v.reason | v.ahead | v.ran_into | (v.hub & v.hub_bad_now if HUB else v.hub & False)),
                                                          v.keep, v.music | v.stems),
}
_RAN_SCALED = ("horde needs horde / peak parts", "boss gets a peak, all stems in", "a fight never lands on a calm part",
               "a lull gets calm music", "a fight gets a fast move, not a long blend", "deep in a horde it stays in the song")
_NEW_AHEAD = [
    ("a late move is a miss: the song ran into a part that doesn't fit", "2026-12-20 user + interview: 'running into the misfit "
     "part and jumping away after it is a miss, worth far less than moving in time' - once the song itself has crossed into "
     "a part that doesn't fit the crowd, staying loses heavily and a jump to fitting music wins only a small share",
     lambda v: (v.ran_into,
                np.maximum((v.ran_fit & v.inside & (v.after <= 8.0)) * 1.0,
                           (v.ran_fit & v.change & (v.after <= 8.0)) * np.where(v.ran_has, v.late, 1.0)),
                np.maximum((v.idle & ~(v.rest & (v.ran_need < 0.5)) | v.accent) * 1.0, (v.music & ~v.ran_fit) * 1.0)),
     RAN_WIN * 3.5, 6.0),
]


def _nojump(cond):
    return lambda v: cond(v) & v.int_reason


_CHANGED_NOJUMP = {         # CONDUCTOR_FB_CROWD_NOJUMP, on POINTS: no in-song jump wins without an intensity reason
    "a medium moment gets a quick insert or layer": lambda v: (
        (v.m_medium | v.crowd12) & (v.since_acc >= 8),
        v.accent & (v.after <= 2.5) | v.stems & ~v.rest & (v.bars <= 2.0) & v.fight_on
        | _nojump(lambda v: v.inside & (v.bars <= 1.0) & (v.after <= 4.0))(v),
        (v.change | v.music & (v.after > 6)) & ~v.wrong | v.keep),
    "deep in a horde it stays in the song": lambda v: (
        (v.horde | v.boss) & v.has & ~v.ending,
        _nojump(lambda v: v.inside & v.right & (v.bars <= 2.0))(v) | v.stems & ~v.rest & (v.bars <= 2.0) & v.m_any,
        v.change * (1.0 - v.late)),
    "a fight gets a fast move, not a long blend": lambda v: (
        v.fight_on | v.up, _nojump(lambda v: v.inside & v.right & (v.bars <= 2.0))(v), v.inside & (v.bars >= 3.5)),
}
_CHANGED_NOJUMP_1219 = {    # ... on POINTS_1219 (CONDUCTOR_GOALS_1219)
    "a medium moment gets a quick insert or layer": lambda v: (
        (v.m_medium | v.crowd8 | v.crowd12) & v.answer_ok,
        v.accent & v.in_bar | v.short_remix
        | _nojump(lambda v: v.inside & (v.bars <= 1.0) & (v.after <= np.maximum(4.0, v.bar_s + NEXT_BAR_TOL)))(v),
        (v.change | v.music & (v.after > 6)) & ~v.wrong | v.keep),
    "deep in a horde it stays in the song": lambda v: (
        (v.horde | v.boss) & v.has & ~v.ending,
        _nojump(lambda v: v.inside & v.right & (v.bars <= 2.0))(v) | v.short_remix & (v.m_any | v.crowd8), v.change * (1.0 - v.late)),
    "a fight gets a fast move, not a long blend": lambda v: (
        (v.fight_on | v.up) & ~v.fh, _nojump(lambda v: v.inside & v.right & (v.bars <= 2.0))(v), v.inside & (v.bars >= 3.5)),
}
_NEW_NOJUMP = [
    ("the position only moves for intensity", "2026-12-20 user: 'the song position only moves to keep the intensity, or change "
     "it'; a crowd moment never moves the song's position - it gets a short remix / ducking on the bar, an inserted drop, a layer "
     "or a short blend that returns. An in-song jump loses unless the part playing doesn't fit, the song is about to run into "
     "(or ran into) a part that doesn't, a major moment or a foreseen first horde changes what fits, or the song runs out",
     lambda v: (np.ones_like(v.boss), np.zeros_like(v.music), v.inside & ~(v.int_reason | v.fh)), 0.0, 2.5),
]


def _no_hub_win(fn):
    return lambda v: (lambda r: (r[0], r[1] & ~v.hub if r[1].dtype == bool else r[1] * ~v.hub, r[2] | v.rest & v.hub
                                 if r[2].dtype == bool else np.maximum(r[2], (v.rest & v.hub) * 1.0)))(fn(v))


_HUB_REST = ("a long calm stretch with nobody near may rest",)
_HUB_LEAVE = ("another song only when this one has nothing that fits, or is due",)
_NEW_HUB = [
    ("the hub is always calm", "2026-12-20 user: 'in the Mourningstar, always calm: only calm songs; the net picks parts "
     "itself'; music out only as part of a song change (there is no such move: here, music out loses). A move to a calm "
     "part (explore / bridge) of a calm song wins when the song or the part playing isn't calm; landing anywhere else, "
     "a song change to a song that isn't calm, an intense insert, music out, or staying on music that isn't calm lose",
     lambda v: (v.hub, v.hub_bad_now & v.hub_ok, v.music & ~v.hub_ok | v.rest | v.ins_hot | v.keep & v.hub_bad_now), 2.0, 3.0),
]
# ── 2026-12-21 pass 25 (CONDUCTOR_FB_LOOP): the user's rule for moves that stay at the same intensity ─────────────────
# "Keep playing" is the default while the part fits. Loop only when the song's own next part, within the window
# (loops.window), leaves what the crowd needs as it arrives; land before it, not bars early, over 1-2 bars. A needed loop is
# never "too soon after the last move"; a needless one has no excuse. Every point is laid through _loop_safe, so no other
# point can pay a needless loop or fine a needed one.
def _loop_point(sel):
    """'Change before the song does', in the window: a loop that lands on fitting music just before the part wins (more when
    more fitting music is left there), letting the song run on loses, and so does a loop that lands late, early or on music
    that doesn't fit. Further off (up to HOT_S), only another song counts, where this one has nothing that fits or is due:
    its blend is long. A boss' peak from a horde part, and a new song that is due, may land after the line."""
    def fn(v):
        when = sel(v) & (v.need_now | v.swap_far)
        left = np.where(v.left_same > v.win, 0.7 + 0.3 * np.clip((v.left_same - v.win) / (2.0 * v.win), 0.0, 1.0), 0.4)
        other = v.ahead_fit & v.in_time & ~v.same
        win = np.maximum(v.loop_ok * left * (1.0 - 0.6 * v.late), np.maximum((other & v.inside) * 1.0, (other & v.change) * np.where(v.ahead_has, v.late, 1.0)))
        near = np.where(v.need_now, 1.0, np.clip((HOT_S - v.ahead_s) / HOT_S, 0.0, 1.0) * 0.45)
        stay = (v.idle & ~(v.rest & (v.ahead_need < 0.5)) | v.accent) * near
        bad = (v.same & v.need_now & ~v.loop_ok) * 1.0
        bad = np.maximum(bad, (v.inside & ~v.same) * np.where(v.ahead_fit, np.where(v.in_time, 0.0, 0.4), 1.0))
        bad = np.maximum(bad, v.change * np.where(v.ahead_fit & v.in_time, 0.0,
                                                  np.where(v.ahead_fit, np.where(v.ahead_has, 1.0 - v.late, 0.25), 1.0)))   # nothing here fits: late is
        return when, win, np.maximum(stay, bad)
    return fn


_CHANGED_LOOP = {
    "a calm stretch doesn't run into the song's intense part": _loop_point(lambda v: v.ahead_need < 0.5),
    "a fight doesn't run into the song's calm part": _loop_point(lambda v: v.ahead_need >= 0.5),
    # counted from the END of the last move (since_end); a needed move is no flurry, whatever else moves then still is
    "no flurry of moves": lambda v: ((v.since_end < 8) & ~v.wrong & ~v.ending & ~v.ran_into,
                                     v.keep & ~v.need_now & ~(v.hub & v.hub_bad_now), (v.music | v.stems) & ~v.needed),
    "leaves the music alone without a reason": lambda v: (~(v.reason | v.need_now | v.swap_far | v.ran_into | v.hub & v.hub_bad_now),
                                                          v.keep, v.music | v.stems),
    # a major moment moves the song only when the music has to change; at the right intensity it gets a layer, an insert or a
    # short remix ("crowd moments never move the position")
    "a major moment gets a real move": lambda v: (
        v.m_major & v.answer_ok, v.change | v.inside & ~v.same | v.same & v.needed | ~v.misfit_now & (v.accent | v.short_remix) | v.drop_move & ~v.same,
        v.keep | v.stems & ~v.short_remix | v.misfit_now & v.stems),
}
_FAST = ("a fight gets a fast move, not a long blend",)      # "fast up, long down" (2026-12-21 user): up over more than 2 bars loses,
#                                                              down, and up to a boss' peak from an intense part, may be long
_NEW_LOOP = [
    ("a calm / intense part that fits just plays on", "2026-12-21 user: 'we can just keep the same intensity playing without the need "
     "for a change, unless the song is about to change the target intensity' - a jump inside the song that stays at the same "
     "intensity with nothing wrong coming in the next couple of bars is a miss",
     lambda v: (np.ones_like(v.boss), np.zeros_like(v.music), v.needless), 0.0, 4.0),
    ("a calm / intense loop is 1-2 bars", "2026-12-21 user: 'short blends that match up with bar breaks and or have very short fades ... "
     "you're not going to have like an 8-bar blend'",
     lambda v: (np.ones_like(v.boss), np.zeros_like(v.music), v.same & ~v.short), 0.0, 3.0),
]


_KEEPS = ("moves and ducks follow the bar", "a song near or past its length is left")   # hold for a needed loop too (G5, G6)


def _loop_safe(nm, fn):
    if nm in _CHANGED_LOOP:
        return fn

    def safe(v):
        when, win, lose = fn(v)
        if nm in _HUB_LEAVE:                                  # the hub, the wrong part playing and no way to a calm one in this song
            when = when & ~(v.hub & v.hub_bad_now & ~(v.to_calm & v.inside).any(1, keepdims=True))
        if nm in _FAST:
            if HD.ON:                                          # long is fine when it sounds like the fight all along
                win = np.maximum(win * 1.0, (v.inside & v.right & (_low(v) <= _free(v))) * 1.0)
                lose = (v.inside & (_low(v) > _free(v))) * 1.0
            else:
                lose = np.maximum(lose * 1.0, (v.inside & (v.now < SKIRMISH) & (v.land >= SKIRMISH) & ~v.short) * 1.0)
        off = (v.loop_ok if nm not in _KEEPS else False) | (v.inside & ~v.same & (v.right | v.to_calm) & (v.now >= SKIRMISH) if nm in _FAST else False)
        return when, np.where(v.needless, 0, win), np.where(off, 0, lose) if np.ndim(off) else lose
    return safe


if HD.ON:
    # what the crowd needs is what must be heard on the way too: a horde or a boss = intense, a fight = not calm
    _low = lambda v: v.h_calm + v.h_mid * (v.horde | v.boss)
    _free = lambda v: np.where(v.now >= SKIRMISH, HD.TOL_S, 2.0 * v.bar_s + HD.TOL_S)      # from a calm part: about 2 bars to get there
    _NEW_LOOP[-1] = (
        "a blend that stays at the same intensity sounds like it all the way", "2026-12-21 user: 'we should never hear a different "
        "level of intensity when we're trying to stay within the same level' - of any length, as long as that holds",
        lambda v: (np.ones_like(v.boss), np.zeros_like(v.music),
                   (v.same | v.change & (v.h_wrong > 0)) * np.where(v.h_wrong > HD.TOL_S, np.clip(v.h_wrong / 4.0, 0.4, 1.0), 0.0)), 0.0, 5.0)
    _NEW_LOOP.append((
        "a blend in a fight sounds like the fight", "2026-12-21 user: blends 'need to be at the right intensity as well' - calm music heard "
        "on the way to an intense part, in a fight, loses by its seconds (the build for a horde that is still coming does not)",
        lambda v: (v.fight_on & ~v.fh, v.right & (_low(v) <= _free(v)) & ~v.needless & (v.inside | (v.change & (v.late > 0.25))),
                   v.music * np.clip((_low(v) - _free(v)) / 6.0, 0.0, 1.0)), 0.5, 5.0))
LOOP_NEW = tuple(p_[0] for p_ in _NEW_LOOP)


def loop_exam(F, T, empty, pick, limit: float = 0.0):
    """({"missions" / "hub": {point: exam row}}, [what fails the limit]) of a pick on the pass 25 points. A point with a
    winning move on offer is held to "wrong when it could", one that only forbids to "wrong"."""
    FK = F if isinstance(F, list) else [F]
    F = FK[0]
    v = _V(F, T)
    hub, out, bad = v.hub[:, 0], {}, []
    names = AHEAD_POINTS + LOOP_NEW + ("no flurry of moves", "the position only moves for intensity",
                                       "a late move is a miss: the song ran into a part that doesn't fit", "the hub is always calm")
    r = np.arange(len(pick))
    for where, q in (("missions", ~hub), ("hub", hub)):
        if not q.any():
            continue
        ex = exam([x[q] for x in FK], T[q], empty[q], np.asarray(pick)[q])
        out[where] = {n: ex[n] for n in names if n in ex and ex[n]["moments"]}
        w = _V(F[q], T[q])
        p_ = (r[:int(q.sum())], np.asarray(pick)[q])
        same = w.same[p_]
        out[where]["(picks) jumps that stay at the same intensity"] = {
            "decisions": int(q.sum()), "share": round(float(same.mean()), 4), "needless": int(w.needless[p_].sum()),
            "needed, in time": int(w.loop_ok[p_].sum()), "decisions where one is needed": int(w.need_now.sum()),
            "... and one is on offer": int((w.loop_ok & ~empty[q]).any(1).sum())}
        for n in AHEAD_POINTS + LOOP_NEW + (("the hub is always calm",) if where == "hub" else ()):
            e = out[where].get(n)
            x = None if e is None else e["wrong when it could"] if e["wrong when it could"] is not None else e["wrong"]
            if limit > 0 and x is not None and e["moments"] >= 100 and x > limit:
                bad.append(f"pass 25, {where}: the teachers lose on '{n}' {x:.0%} of the time (max {limit:.0%})")
    return out, bad


AHEAD_POINTS = ("a calm stretch doesn't run into the song's intense part", "a fight doesn't run into the song's calm part")
P24_POINTS = AHEAD_POINTS + tuple(p_[0] for p_ in _NEW_AHEAD + _NEW_NOJUMP + _NEW_HUB) + tuple(_CHANGED_NOJUMP)
_LISTS: dict = {}


def _scale_ran(fn):
    return lambda v: (lambda r: (r[0], r[1] * np.where(v.ran_into, RAN_WIN, 1.0), r[2]))(fn(v))


def _p24(base: list, goals: bool, loop: bool = False) -> list:
    """The pass-24 points laid over `base` (each by its own switch)."""
    ch = {}
    if NOJUMP:
        ch.update(_CHANGED_NOJUMP_1219 if goals else _CHANGED_NOJUMP)
    if AHEAD:
        ch.update(_CHANGED_AHEAD)
    out = []
    for nm, why, fn, w, l in base:
        fn = ch.get(nm, fn)
        if AHEAD and nm in _RAN_SCALED:
            fn = _scale_ran(fn)
        if HUB and nm in _HUB_REST:
            fn = _no_hub_win(fn)
        if HUB and nm in _HUB_LEAVE:                      # in the hub a song that isn't calm has nothing that fits
            fn = (lambda f_: lambda v: (lambda r: (r[0] & ~v.hub_leave, r[1], r[2]))(f_(v)))(fn)
        out.append((nm, why, fn, w, l))
    out = out + (_NEW_AHEAD if AHEAD else []) + (_NEW_NOJUMP if NOJUMP else []) + (_NEW_HUB if HUB else [])
    if loop:                                                  # 2026-12-21 pass 25, over all of them
        out = [(nm, why, _loop_safe(nm, _CHANGED_LOOP.get(nm, fn)), w, l) for nm, why, fn, w, l in out] + _NEW_LOOP
    return out


def active_points(v=None) -> list:
    """The points in force: POINTS_1219 when the moments carry the 2026-12-19 flags (CONDUCTOR_GOALS_1219=1), else POINTS;
    with the rest-span flags on them (CONDUCTOR_FB_REST_SPAN=1) the music-out point is the whole-length one and the
    music-back points are added; with the pass-24 flags on them (FLAGS_A) the pass-24 points of each switch on."""
    goals, span, p24 = (v.goals, v.rest_span, v.p24) if v is not None else (GOALS, REST_SPAN, P24)
    p24 = p24 and P24
    loop = p24 and (v.loop if v is not None else LOOP)
    if not span and not p24:
        return POINTS_1219 if goals else POINTS
    key = (goals, span, p24, loop)
    if key not in _LISTS:
        base = POINTS_1219 if goals else POINTS
        if span:
            base = [(nm, why, _CHANGED_REST.get(nm, fn), w, l) for nm, why, fn, w, l in base] + _NEW_REST
        _LISTS[key] = _p24(base, goals, loop) if p24 else base
        if ONE:
            _LISTS[key] = [(nm, why, _one(nm, fn), w, l) for nm, why, fn, w, l in _LISTS[key]] + (_NEW_HELD2 if HELD2 else [])
        _LISTS[key] = _LISTS[key] + (_NEW_FILL if FILL and loop else []) + (_NEW_INTRO if INTRO else []) + (_NEW_BEGUN if BEGUN and loop else [])
        if FT.ON:
            _LISTS[key] = [(nm, why, CL.wrap(nm, fn), w, l) for nm, why, fn, w, l in _LISTS[key]] + CL.POINTS
    return _LISTS[key]


_ANSWERS = ("a major moment gets a real move", "a medium moment gets a quick insert or layer")


def _one(nm: str, fn):
    """A point under "one answer per moment" (ONE): answered already, nothing asks for another answer, no second one is paid,
    and one that is made loses, a move or a remix as much as a hit."""
    if nm == "no layer on top of the last one":
        return lambda v: (v.held, v.keep, v.second)

    def one(v):
        when, win, lose = fn(v)
        if HELD2 and nm in _ANSWERS:                          # an answer counts when it is heard by the moment's bar line; with
            win = np.asarray(win) * v.on_time                 # no move left that is, the moment is over and nothing is asked
            return when & ~v.held & (win > 0).any(1, keepdims=True), win, lose
        if HELD2:                                             # ... and a late one is not paid as an answer by any other point
            win = np.where((v.m_major | v.m_medium) & v.second & ~v.on_time, 0, win)
        return (when & ~v.held if nm in _ANSWERS else when), np.where(v.held & v.second, 0, win), lose
    return one


# 2026-12-22 (audit): 86 of the net's 144 own build-ups / bridges were left again within ~9 s, the crowd back before they had
# played. What the recording holds next is known here (FLAGS_R's arrive_s); the net has its forecast to learn it from.
_NEW_HELD2 = [
    ("a calm or build part gets the time to play", "2026-12-22 audit: going to its own build-up or bridge and out again a few "
     "seconds later, as the crowd came back - no calm part when enemies are back within 8 s of its landing, no build with less "
     "than 2 s to go",
     lambda v: (~v.boss, np.zeros_like(v.music),
                v.music * (v.land >= 0) * (v.land < SKIRMISH)
                * np.clip((v.after + np.where(v.land == 2, 2.0, PILE_S) - v.arrive_s) / 4.0, 0.0, 1.0)), 0.0, 3.0),
]


def _bridged(v):
    """A needed loop between intense parts: which ones go through the drum fill, which don't; only where a fill is on offer."""
    j = v.inside & v.same & v.needed & (v.now >= SKIRMISH)
    return (j & v.fill).any(1, keepdims=True), j & v.fill, j & ~v.fill


_NEW_FILL = [
    ("one bar of drums bridges a needed jump in a fight", "2026-12-23 user on two quick jumps in a big fight: 'it still has that jumping "
     "kind of aspect of chopping to a different part ... one bar where it just might be the drum ... hitting the toms, to bridge into a "
     "section really quickly' - also between parts that sound alike", _bridged, 2.0, 2.0)]
_NEW_INTRO = [
    ("the next song is introduced over 4 bars or more", "2026-12-23 user on an intense song going to an intense song through a one-bar fill: "
     "'we should be able to do an AI blend there ... nice that it's changing on the drop ... more of an introduction to the song so that "
     "you know it's coming'", lambda v: (np.ones_like(v.boss), np.zeros_like(v.music), v.change & (v.bars < 2.5)), 0.0, 4.0)]   # (counted in the old song's bars: 4 of a faster song can be 3)



def _begun(v):
    """A song under BEGUN_S old that can go on by itself: the part playing fits and goes on, or a move inside the song fits."""
    goes_on = ~v.misfit_now & ~v.need_now & ~v.ran_into & ~v.ending
    inside = (v.inside & (v.loop_ok | v.ran_fit | v.right & v.misfit_now)).any(1, keepdims=True)
    young = np.clip((BEGUN_S + 30.0 - v.song_s) / 30.0, 0.0, 1.0)          # full for a minute, gone at a minute and a half
    when = (young > 0) & (v.late <= 0.25) & ~v.hub_leave & (goes_on | inside)
    return when, np.zeros_like(v.music), v.change * young


_NEW_BEGUN = [
    ("a song that has just begun loops, it is not left", "2026-12-23 scoreboard of the net in the game: 16 of 88 song changes cut a song short, "
     "mostly mid-fight for another song's intense part after 10-40 s, with a fitting part still in the song (G6)", _begun, 0.0, 4.0)]


# 2026-12-21 user (approved): a hit on top of the last one costs twice as much. Teachers only, off by default.
HITS = os.environ.get("CONDUCTOR_FB_HITS", "0") == "1"
HITS_X = 2.0


def score(F, T, empty, scale: float = 1.5):
    """(n moments, moves) to add to the teachers' scores, and how many moments each point is about."""
    S, n = np.zeros(T.shape[:2], np.float32), {}
    v = _V(F, T)
    # micro runs (2026-12-16): CONDUCTOR_FB_X="start of a point's name=multiplier;..." scales single points for one run
    fx = [x.split("=") for x in os.environ.get("CONDUCTOR_FB_X", "").split(";") if "=" in x]
    for nm, _, fn, w, l in active_points(v):
        when, win, lose = fn(v)
        for pre_, mul_ in fx:
            if nm.startswith(pre_.strip()):
                w, l = w * float(mul_), l * float(mul_)
        if HITS and nm == "no layer on top of the last one":
            l *= HITS_X
        S += (when * win * ~empty).astype(np.float32) * np.float32(scale * w) - (when * lose * ~empty).astype(np.float32) * np.float32(scale * l)
        n[nm] = round(float(when.mean()), 3)
    # breaking off a song that has hardly begun is worse than leaving it a little early
    S -= begun_pen(v, empty) * 2 * scale
    return S, n


def score_over(FK, T, empty, scale: float = 1.5):
    """score(), the mean over the likely futures. FK: one flag table per draw (nn/known.py), or a single one."""
    S = n = None
    for F in FK:
        s_, n_ = score(F, T, empty, scale)
        S, n = (s_, n_) if S is None else (S + s_, {k: v + n_[k] for k, v in n.items()})
    return S / np.float32(len(FK)), {k: round(v / len(FK), 3) for k, v in n.items()}


def begun_pen(v, empty):
    """(n, moves) "breaking off a song that has hardly begun", before its 2 x scale. 2026-12-20 (CONDUCTOR_HUB_TRAIN): not in
    the hub on a song that isn't calm - that song is to be left at once."""
    pen = (v.has & v.change & ~empty) * (np.clip((60.0 - v.song_s) / 60.0, 0, 1) * (1 - v.late)).astype(np.float32)
    return pen * ~v.hub_leave if HUB else pen


KEPT = "wrong where it could be kept"                       # (teacher_target.KEPT)
LIKELY = "right where it is likely"                         # (exam_over: only where one move gets it right in half the futures or more)


def exam_over(FK, T, empty, pick, chunk: int = 2048) -> dict:
    """exam() over the likely futures (nn/known.py), against what can be reached without knowing which one comes: "right when it
    could" is the share of what the best single move of each decision would get, "wrong when it could" and KEPT are what is lost
    beyond the move that loses least. The plain numbers stay beside them."""
    pick, K, tot = np.asarray(pick).astype(int), len(FK), {}
    for a in range(0, len(pick), chunk):
        q = slice(a, a + chunk)
        E, pk, r, acc = empty[q], pick[q], np.arange(len(pick[q])), {}
        for F in FK:
            v = _V(F[q], T[q])
            for nm, _, fn, _, _ in active_points(v):
                when, win, lose = fn(v)
                full = lambda x: np.broadcast_to(np.asarray(x), E.shape)
                w, win, lose = np.asarray(when)[:, 0].astype(bool), (full(win) >= 0.5) & ~E, (full(lose) >= 0.5) & ~E
                can, kept = w & win.any(1), w & (~lose & ~E).any(1)
                x = acc.setdefault(nm, [np.zeros(8), np.zeros(E.shape, np.uint8), np.zeros(E.shape, np.uint8), np.zeros(E.shape, np.uint8)])
                x[0] += (w.sum(), can.sum(), kept.sum(), (lose[r, pk] & w).sum(), (win[r, pk] & can).sum(), (lose[r, pk] & can).sum(),
                         (lose[r, pk] & kept).sum(), 0)
                x[1] += win & can[:, None]
                x[2] += lose & can[:, None]
                x[3] += lose & kept[:, None]
        for nm, (n, wi, lc, lk) in acc.items():
            low = lambda y: np.where(E, 255, y).min(1)
            top = np.where(E, 0, wi).max(1)
            lik = top * 2 >= K
            t = tot.setdefault(nm, np.zeros(14))
            t += np.concatenate([n, [top.sum(), low(lc).sum(), low(lk).sum(), wi[r, pk][lik].sum(), top[lik].sum(), lik.sum()]])
    out, d = {}, lambda x, y: round(float(x / y), 3) if y else None
    for nm, (mo, cn, kn, wr, rt, wc, kw, _, best, fc, fk, rl, bl, nl) in tot.items():
        out[nm] = {"moments": int(round(mo / K)), "wrong": d(wr, mo), "right when it could": d(rt, best), "wrong when it could": d(wc - fc, cn),
                   LIKELY: d(rl, bl), "likely": int(nl), KEPT: d(kw - fk, kn), "no winning move on offer (share)": d(mo - cn, mo), "wrong n": int(round(wr / K)), "could": int(round(cn / K)),
                   "right n": int(round(rt / K)), "could be kept": int(round(kn / K)), "cannot be kept (every move breaks it)": int(round((mo - kn) / K)),
                   "plain: right when it could, the best possible, wrong when it could, " + KEPT: [d(rt, cn), d(best, cn), d(wc, cn), d(kw, kn)]}
    return out


def exam(F, T, empty, pick) -> dict:
    """{point: how often it comes up, how often the pick loses, how often it wins when a winning move was on offer}. F: a list = exam_over()."""
    if isinstance(F, list):
        if len(F) > 1:
            return exam_over(F, T, empty, pick)
        F = F[0]
    v, out, r = _V(F, T), {}, np.arange(len(pick))
    for nm, _, fn, _, _ in active_points(v):
        when, win, lose = fn(v)
        w, win, lose = when[:, 0], (np.asarray(win) >= 0.5) & ~empty, (np.asarray(lose) >= 0.5) & ~empty
        can = w & win.any(1)
        out[nm] = {"moments": int(w.sum()), "wrong": round(float(lose[r, pick][w].mean()), 3) if w.any() else None,
                   "right when it could": round(float(win[r, pick][can].mean()), 3) if can.any() else None,
                   # 2026-12-20: how often the pick loses where a winning move was on offer (the pass-24 teacher check)
                   "wrong when it could": round(float(lose[r, pick][can].mean()), 3) if can.any() else None,
                   "no winning move on offer (share)": round(float(1.0 - can.sum() / w.sum()), 3) if w.any() else None}
    return out
