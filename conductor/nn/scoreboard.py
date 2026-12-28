"""The scoreboard: tests that can see progress (2026-12-19 training fix, phase A; docs/ARCHITECTURE.md).

One net is played through the real live path (net_director.snippet: the live director and the real player, no sound card)
on missions it never trained on, with set seeds of the director's dice, and scored with continuous
measures that each carry a 95 % interval. No tick count, no gate number: the tick list (nn/goal_check.ticks) is read off
these measures, and two nets are compared measure by measure with a paired test on the missions and seeds both played.

  python -m conductor.nn.scoreboard missions                      the held-out missions, the spares, the marked ones
  python -m conductor.nn.scoreboard render <model.pt> [--set 12x1] [--seeds 0,1,2] [--only held|marked] [--minutes N] [--redo] [--quick]
  python -m conductor.nn.scoreboard score <model.pt | tag> [--set 12x1] [--cpu]
  python -m conductor.nn.scoreboard compare <a.pt | tag> <b.pt | tag> [...] [--set 12x1] [--cpu]      a = the old net, b = the new one
  python -m conductor.nn.scoreboard run <model.pt> [...]          render + score

  --set     missions x seeds of the held-out set: 12x1 (the default), 12x2, 3x3 (the only one until 2026-12-22); the
            default for every command, and for rounds, can be set with SCOREBOARD_SET (no CONDUCTOR_ in front: not a net's switch)
  --quick   the first held-out mission, seed 0, 2 minutes: a smoke test. Its board says "quick": true and is never compared.
  --cpu     the intervals on the CPU (the default is the GPU; with the game running a GPU job is refused, exit 75)

Where things go: CONDUCTOR_SCOREBOARD_DIR, else cache/nn/scoreboard:
  <net tag>/c_<code>/<recording>_m<k>_s<seed>.json    one render (the timeline, the cues, the layers); <code> = code_hash(),
                                             the code that shapes a render. Another code = another folder: played again,
                                             the older renders and boards stay. Straight in <net tag>/: from before 2026-12-22,
                                             code not known, taken as different from every other
  <net tag>/c_<code>/board_g4r3g2_<set>.json, blocks_*.npz   the measures with their intervals; the blocks compare() reads
  compare_<a>_vs_<b>_*.json
The net tag is <model file name>_<first 8 of its md5>: models/conductor_net.pt changes content under one name.

What is rendered
  held-out missions   HELD12 (or its first three, HELD), from cache/nn/holdout.json "hold", that no pass trained on and the user never
                      marked. They feed every measure but the marks. Rendered from the mission's start to victory.
  marked missions     every mission with a marks file, to 10 s past its last mark. They feed only the two marks measures.
A render is one process per net: the net's switches (models/<net>.env.json) are set before anything of the net is loaded,
after every other CONDUCTOR_* variable has been taken out of the environment.

The measures (per 60 s block of every render; see measures())
  fit             the playing part fits the crowd (horde / peak part with a crowd or boss; calm part in a real lull)
  silence_bad     all music out outside a real lull;   silence_crowd: with a crowd or boss;   silence: all of it
  fidget          audible moves a minute with nothing to justify them;   fidget_strict: with no moment before them
  whole           something turned down between moments
  once            major / medium moments answered by the next bar (the one after it when that is < 0.5 s away), exactly
                  once: a second switch the crowd asks for is not a second answer;   answered: at all
  marks           held-out marks answered (the 2026-12-19 rule) minus the same moves shifted in time;   marks_seen
  plain           switches that are a plain quick fade / cut;   onbeat: switches within 30 ms of phase
  boss            drums, bass and melody all up while a boss is alive
Information only (stays(); no interval, no tick, no verdict): the longest time and the share of time inside one 32 s stretch of a song, and how many of the
net's own build-ups / bridges are left again within 9 s.
Intervals: a block bootstrap, the 60 s blocks resampled inside each mission and the seeds resampled, 4000 times, as one
batched torch job; from MISSIONS_MIN held-out missions on, whole missions are resampled instead. compare() takes the missions
and seeds both nets have and gives, per measure, "clear" (2026-12-22, the verdict's and the promotion's word: perm_test,
p < CLEAR_P, the same both ways), "paired" (the 95 % interval of the difference excludes 0) and "separate" (the two 95 %
intervals do not overlap: the promotion wording until 2026-12-22).

Nothing here runs in the game and nothing here trains. The module imports nothing of the net at import time, so the
net's switches can be set first.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REC = os.path.join(HERE, "recordings")
# 2026-12-21 (rule 3): the moments every net is scored on use reflex.KILL_STANDOUT, and hits a minute / stacked hits are measured
VERSION = 1
# Boards and renders carry this number. score() and compare() refuse renders of another epoch ("re-render"). Whoever
# changes what the live director does with every new switch OFF raises it; the code hash in a board is information only
# (the director's files change with every package of the fix, flags off, without changing what it plays).
# 2 (2026-12-21): a song's hits are loaded when it starts (before: 15-30 s of the replay later), so hits are counted fairly
RENDER_EPOCH = 3        # 3 (2026-12-21): renders log what is heard during a blend; fit reads it there
G2_RULE = 2                            # 2 (2026-12-22 user): a moment too close to its bar line may be answered on the next one; a second
#                                        switch the crowd asks for is no second answer; leaving a stuck song is due. Boards
#                                        counted before are counted again from their renders (recount()), under a new name
SFX = "_g4r3g2"                        # boards, blocks and compares by that rule have their own files: an older one is never
#                                        overwritten, nor compared with a new one
G4_RULE = 4                            # 2026-12-21: jumps that stay at the same intensity no longer count in "plain". Boards
#                                        written before say nothing here: rounds.scoreboard counts them again (same renders)
HELD = (("darktide_2026-12-18_224345", 0), ("darktide_2026-12-16_202902", 0), ("darktide_2026-12-12_210930", 3))
# 2026-12-22 (audit): three missions x three seeds see a change of +12-13 points in "once"; the net's effect also differs from
# mission to mission, which seeds cannot average out. The nine spares, checked that day: 12+ minutes, enemy telemetry, no
# marks, "held" in every rounds/*/missions.json and unseen in every pass report from pass 14 on (12-11_tonight, whose copy
# is 12-12_184526, was unseen in pass 13 too, where today's nets start; the nets of pass 10 and 11 may have trained on it).
# Pinned by name: a new recording never gets in by itself.
HELD12 = HELD + (("darktide_2026-12-11_tonight", 0), ("darktide_2026-12-12_210930", 1), ("darktide_2026-12-13_192018", 0),
                 ("darktide_2026-12-13_192018", 1), ("darktide_2026-12-14_214214", 1), ("darktide_2026-12-14_214214", 4),
                 ("darktide_2026-12-14_214214", 5), ("darktide_2026-12-14_214214", 6), ("darktide_2026-12-18_224345", 3))
SEEDS = (0, 1, 2)
# missions x seeds. 12x1 = 276 minutes a net against 238 for 3x3 (+16 %). Standard error of a difference between two nets,
# from five boards (3x3 / 12x1 / 12x2): once 0.028 / 0.024 / 0.017, answered 0.049 / 0.032 / 0.027, fit 0.014 / 0.012 /
# 0.008, fidget 0.32 / 0.17 / 0.16. Seen 8 times in 10 by perm_test (simulated from these): once + 11 / 10 / 8 points, fit
# + 5.5 / 4.5 / 3.5. 12x2 sees more still, for 2.3 times the playing (about 5 minutes more a net).
DEFAULT_SET = os.environ.get("SCOREBOARD_SET") or "12x1"
MISSIONS_MIN = 10                     # from this many held-out missions on, whole missions are the unit (2 ** 10 flips: p down to 0.002)
CLEAR_P = 0.01                        # a measure is clearly better / worse below this (two-sided; ~15 measures are looked at)
PERM_MAX = 20000                      # more ways to swap than this: that many are drawn
COMPARE_RULE = 2                      # 2 (2026-12-22): perm_test. A compare file by another rule is made again (rounds.compare_rows)
LEFT_S = 9.0                          # stays(): a build-up / bridge left again this soon
QUICK_MIN = 2.0
BLOCK_S = 60.0
BOOT = 4000
EXIT_GAME = 75                        # not run / stopped: the game is running
MIN_VRAM_MB = 1500
MIN_FOE = 50                          # foe_20 readings a mission needs to count as "has enemy telemetry"
MARK_PAD_S = 10.0                     # a marked mission is rendered to this long after its last mark
KEEP_ENV = ("CONDUCTOR_SCOREBOARD_DIR", "CONDUCTOR_CHECKS_1219")
# the code that shapes a render (code_hash): the director, the player, the ways to blend, what they read of a song and of the
# game, and the net with its inputs. Taken from what net_director imports, without what only trains, rates, shows or prepares
# songs. In doubt a file is in: one too many costs a render of the parent (~5 minutes), one missing a false verdict.
CODE_FILES = tuple("conductor/" + f + ".py" for f in (
    "net_director players dry cue routes reflex states state_label director moments events profile strip policy sections song_roles "
    "library train_libs playlists rolemap wrongparts analysis ml_apply tempo grid beatgrid joins joinmodel jumps loops hits hooks "
    "accents stingers vocals nn/conductor_net nn/gpu_routes nn/gpu_render nn/tiers nn/state_in nn/decisions nn/event_feats "
    "nn/feedback nn/fight nn/clash nn/net_ear nn/join_ear nn/foresee nn/heard nn/mission_end nn/airlock nn/loops nn/ahead nn/beatlock nn/stem_room nn/seam nn/wave "
    "nn/selftrain nn/shadow nn/rollout nn/song_prep").split()) + ("profiles/darktide.json",)
TL_COLS = ("t", "foe_20", "kills_5s", "top (melody) target", "drums+bass (layer) target", "boss", "drums target", "part", "part ahead")
# what the measures read
CROWD_N, CROWD_S = 8.0, 4.0           # a crowd: 8+ near on average over the last 4 s (feedback.flags "horde"), or a boss
LULL_N, LULL_S = 3.0, 10.0            # a real lull: 3 or fewer near for the whole last 10 s, no boss
SILENT = 0.05                         # melody and drums + bass both under this: all of the music is out
DOWN, FULL = 0.95, 0.9                # something is turned down / everything is up
MOMENT_BACK_S = 10.0                  # a moment justifies moves this long after it (teacher_target.MOMENT_BACK_S)
RUN_INTO_S = 12.0                     # "part ahead": the part the song is in this much later (teacher_target.RUN_INTO_S)
MISFIT_S = 2.0                        # the part did not fit for most of this long before a move: the move is justified
DUE = 0.8                             # a song change from this share of the song's length on is justified
# measure -> which way is better. The order is the order of the table.
BETTER = {"fit": "higher", "fit_literal": "higher", "silence": "lower", "silence_bad": "lower", "silence_crowd": "lower",
          "fidget": "lower", "fidget_strict": "lower", "whole": "lower", "once": "higher", "answered": "higher",
          "marks": "higher", "marks_seen": "higher", "plain": "lower", "boss": "higher", "onbeat": "higher",
          "hits": "lower", "stacked": "lower",
          "fit_fight": "higher"}              # 2026-12-25: "fit" by what happens to the player (nn/fight.py); looked at, promotes nothing yet
KEYS = tuple(BETTER)
MARK_KEYS = ("marks", "marks_seen")
# promotion (plan section 2 "Promotion", contract R14; changed 2026-12-21 and 2026-12-22): the new net is clearly better
# (perm_test, p < CLEAR_P) on one of PROMOTE_ON, its silence outside a lull is within the goal line (or better than the old
# net's with intervals apart), and it is clearly worse, by the same test, on none of GUARDED. Until 2026-12-22 only fit
# counted, with intervals that do not overlap. Until 2026-12-21 silence had to be clearly better too: impossible once the
# net in the game is at 0.1 %. The gate guard (nn/gate_compare.guard) and the user's ear come after.
PROMOTE_ON = ("fit", "once")
SILENCE_LINE = {"silence_bad": 0.02, "silence_crowd": 0.005}      # docs/goals.md G7b (rounds.MET holds the same lines)
GUARDED = ("fit", "silence_bad", "silence_crowd", "fidget", "whole", "once", "marks", "plain", "boss", "onbeat")


class GameStarted(RuntimeError):
    """Darktide is running: no render, no GPU job."""


# ── where things are ───────────────────────────────────────────────────────────────────────────────────────
def root() -> str:
    return os.environ.get("CONDUCTOR_SCOREBOARD_DIR") or os.path.join(HERE, "cache", "nn", "scoreboard")


def model_path(model: str) -> str:
    return model if os.path.isabs(model) else os.path.join(HERE, model)


def md5_of(path: str) -> str:
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tag_of(model: str) -> str:
    """<model file name without .pt>_<first 8 of the file's md5>."""
    p = model_path(model)
    return f"{os.path.splitext(os.path.basename(p))[0]}_{md5_of(p)[:8]}"


def _tag(arg: str) -> str:
    """A command-line net: a model file, or the tag of renders already made."""
    return tag_of(arg) if os.path.isfile(model_path(arg)) else arg


def _suffix(cap, quick: bool) -> str:
    return "_quick" if quick else "" if cap is None else f"_cap{float(cap):g}"


def parse_set(label: str) -> tuple:
    """"12x1" -> (the held-out missions, the seeds)."""
    m, _, n = str(label).partition("x")
    if m not in ("3", "12") or n not in ("1", "2", "3", "4", "5"):
        raise RuntimeError(f"scoreboard: --set is 3 or 12 missions x 1 to 5 seeds (12x1, 12x2, 3x3), not {label!r}")
    return (HELD if m == "3" else HELD12), tuple(range(int(n)))


def _set_sfx(label) -> str:
    return "" if label in (None, "3x3") else f"_{label}"                 # (3x3 keeps the names it had when it was the only one)


def home(tag: str, code=None) -> str:
    """The folder of a net's renders by one code; None = the ones from before the code was kept (straight in <tag>/)."""
    return os.path.join(root(), tag, f"c_{code}") if code else os.path.join(root(), tag)


def homes(tag: str) -> list:
    """[code or None] of every folder of a net that holds renders: today's code first, then the newest."""
    d, out = os.path.join(root(), tag), []
    for f in os.listdir(d) if os.path.isdir(d) else []:
        if f.startswith("c_") and os.path.isdir(os.path.join(d, f)):
            out.append(f[2:])
    now = code_hash() if out else None
    out.sort(key=lambda c: (c == now, os.path.getmtime(home(tag, c))), reverse=True)
    return out + [None]


def render_path(tag: str, stem: str, k: int, seed: int, cap=None, quick: bool = False, code=None) -> str:
    return os.path.join(home(tag, code), f"{stem}_m{int(k)}_s{int(seed)}{_suffix(cap, quick)}.json")


def board_file(tag: str, cap=None, quick: bool = False, code=None, label=None) -> str:
    """Where score() writes a net's board. A capped (--minutes) board has its own file. A quick board is written as
    board.json only while no full board is there (a round's smoke test reads board_path()); else as board_quick.json."""
    d = home(tag, code)
    if quick:
        p = os.path.join(d, f"board{SFX}.json")
        try:
            full = os.path.exists(p) and not json.load(open(p, encoding="utf-8")).get("quick")
        except (OSError, ValueError):
            full = False
        return os.path.join(d, "board_quick.json") if full else p
    return os.path.join(d, f"board{SFX}{_set_sfx(label)}.json" if cap is None else f"board_cap{float(cap):g}.json")


def board_for(model: str, label=None) -> str:
    """Where the board of a net (a model file or a tag) by TODAY's code and one held-out set is, made or not (rounds)."""
    return board_file(_tag(model), code=code_hash(), label=label or DEFAULT_SET)


def board_path(model: str) -> str:
    """The board of a net (a model file or a tag) there is: today's code and set first, then the newest code, then the old
    place (also when there is none at all)."""
    tag = _tag(model)
    for c in homes(tag):
        for lb in (DEFAULT_SET, "12x1", "12x2", "3x3"):
            p = board_file(tag, code=c, label=lb)
            if os.path.exists(p):
                return p
    return board_file(tag)


def clean_env() -> list:
    """Every CONDUCTOR_* variable but the scoreboard's own goes: rollout.apply_env only ADDS the net's switches, so a
    switch left in the shell would be played by a net that never had it. Returns the names taken out."""
    gone = [k for k in os.environ if k.startswith("CONDUCTOR_") and k not in KEEP_ENV]
    for k in gone:
        del os.environ[k]
    return gone


def game_running() -> bool:
    import subprocess
    try:
        if os.name == "nt":
            out = subprocess.run(["tasklist"], capture_output=True, text=True, timeout=30).stdout
        else:
            from .rounds import game_running as linux_game     # (2026-12-22: one rule, the game itself only)
            return linux_game()
    except Exception as e:
        print(f"scoreboard: could not look for the game ({e}); taking it as not running", file=sys.stderr, flush=True)
        return False
    return "darktide" in out.lower()


def code_hash(base: str = HERE, files=CODE_FILES) -> str:
    """The code that shapes a render, as 12 letters. Empty lines, lines that are only a comment and the kind of line ending
    do not count: they change no render, and the same tree on the other PC says the same. Never kept: the files may change."""
    import hashlib
    h = hashlib.sha1()
    for f in files:
        try:
            with open(os.path.join(base, *f.split("/")), "rb") as fh:
                ls = [x.rstrip() for x in fh.read().split(b"\n")]
        except FileNotFoundError:
            ls = [b"(no such file)"]
        h.update(f.encode() + b"\0" + b"\n".join(x for x in ls if x and not x.lstrip().startswith(b"#")) + b"\0")
    return h.hexdigest()[:12]


def _dump(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(path + ".tmp", path)


# ── the missions ───────────────────────────────────────────────────────────────────────────────────────────
_INFO: dict = {}


def _info(rec_file: str) -> dict:
    """{"spans": [(start, end)] as moments._missions(end=False) numbers them, "zone": music_zone at each start,
    "foe": foe_20 readings in each, "size"} of one recording. Read-only; kept for the process."""
    if rec_file not in _INFO:
        from .. import moments as M
        path = os.path.join(REC, rec_file)
        ev = M._events(path)
        spans = [(float(a), float(b)) for a, b in M._missions(ev, end=False)]
        zt = [(t, e.data.get("value")) for t, e in ev if e.kind == "state" and e.data.get("group") == "music_zone"]
        ft = np.array([t for t, e in ev if e.kind == "param" and e.data.get("name") == "foe_20"
                       and isinstance(e.data.get("value"), (int, float))], np.float64)

        def zone_at(a):
            z = None
            for tt, v in zt:
                if tt > a + 1.0:
                    break
                z = v
            return z
        _INFO[rec_file] = {"spans": spans, "zone": [zone_at(a) for a, _ in spans],
                           "foe": [int(((ft >= a) & (ft <= b)).sum()) for a, b in spans], "size": os.path.getsize(path)}
    return _INFO[rec_file]


def _holdout() -> dict:
    try:
        return json.load(open(os.path.join(HERE, "cache", "nn", "holdout.json"), encoding="utf-8"))
    except (OSError, ValueError):
        return {"hold": [], "known": []}


def _size(rec_file: str):
    try:
        return os.path.getsize(os.path.join(REC, rec_file))
    except OSError:
        return None


def _marks() -> dict:
    """{the marked recording's file name: [its marks, oldest first]} (kind "wrong" left out, as training)."""
    from . import mark_reward as MR
    return MR.by_recording(None)


def _marked_keys() -> set:
    """{(file size, mission)} of every marked mission: a byte-for-byte copy of a marked recording is marked too."""
    out = set()
    for rec, ms in _marks().items():
        sz = _size(rec)
        if sz is not None:
            out |= {(sz, int(m["mission"])) for m in ms}
    return out


def _marks_of(rec_file: str, k: int) -> list:
    """The marks of one mission, also when the recording is a copy of the marked one under another name."""
    sz = _size(rec_file)
    for rec, ms in _marks().items():
        if rec == rec_file or (sz is not None and _size(rec) == sz):
            got = [m for m in ms if int(m["mission"]) == int(k)]
            if got:
                return got
    return []


def why_not(rec_file: str, k: int, hold=None, marked_keys=None):
    """None when (recording, mission) can be a held-out mission, else why it cannot."""
    hold = set(_holdout()["hold"]) if hold is None else hold
    if rec_file not in hold:
        return "its recording is not in the hold list (cache/nn/holdout.json)"
    if _size(rec_file) is None:
        return "no such recording"
    info = _info(rec_file)
    if not 0 <= k < len(info["spans"]):
        return "no such mission"
    if info["zone"][k] == "hub":
        return "the stretch starts in the hub"
    if info["foe"][k] < MIN_FOE:
        return "no enemy telemetry (foe_20)"
    if (info["size"], int(k)) in (_marked_keys() if marked_keys is None else marked_keys):
        return "the user marked this mission (its marked stretch trains)"
    return None


def eligible() -> list:
    """[(recording file, mission, start, end)]: every mission that could be a held-out one today."""
    hold, mk, out = set(_holdout()["hold"]), _marked_keys(), []
    for rec_file in sorted(hold):
        if _size(rec_file) is None:
            continue
        for k, (a, b) in enumerate(_info(rec_file)["spans"]):
            if why_not(rec_file, k, hold, mk) is None:
                out.append((rec_file, k, a, b))
    return out


def held_out(missions=HELD) -> list:
    """[(recording file name with .jsonl, mission, start, end)] of HELD (or HELD12), on the recording's clock (end = victory).
    Stops when a pinned mission is no longer usable (re-checked at every run)."""
    out = []
    for stem, k in missions:
        why = why_not(stem + ".jsonl", k)
        if why is not None:
            raise RuntimeError(f"scoreboard: the pinned held-out mission {stem} m{k} is not usable: {why}")
        a, b = _info(stem + ".jsonl")["spans"][k]
        out.append((stem + ".jsonl", k, a, b))
    return out


def marked() -> list:
    """[(recording file, mission, start, end of the render)] of every mission with a marks file; the render runs to
    MARK_PAD_S after its last mark (or the mission's end)."""
    out = []
    for rec_file, ms in sorted(_marks().items()):
        if _size(rec_file) is None:
            continue
        spans = _info(rec_file)["spans"]
        for k in sorted({int(m["mission"]) for m in ms}):
            if k < len(spans):
                a, b = spans[k]
                last = max(float(m.get("t_end") or m["t"]) for m in ms if int(m["mission"]) == k)
                out.append((rec_file, k, a, min(b, last + MARK_PAD_S)))
    return out


def marks_clean(rec_file: str, mark_split) -> bool:
    """Are this marked mission's unseen marks really unseen for a net? A net whose checkpoint says "mark_split" kept the
    last share of every marked mission out. Older nets only did so on recordings in the hold list (under the name
    training knows the recording by: a copy is trained under the first name seen); elsewhere the mission trained whole."""
    if mark_split:
        return True
    hd = _holdout()
    known, sz = list(hd.get("known") or []), _size(rec_file)
    name = rec_file if rec_file in known else next((n for n in known if sz is not None and _size(n) == sz), rec_file)
    return name in set(hd.get("hold") or [])


_CANON: dict = {}


def canon_moments(rec_file: str, k: int) -> list:
    """[(seconds into the mission, name, tier)]: the game moments of one mission, the same for every net. The live
    detector (reflex.Moments) fed the recording's own events, started fresh at the mission's start, kill moments on.
    A net's own render logs the moments its switches let it see (CONDUCTOR_KILL_MOMENTS is in some sidecars and not in
    others); nets would be scored on different lists. Stand-in events (training's, for hit marks) are skipped.
    Nothing is cached on disk (kept for the process only)."""
    import collections
    from .. import moments as M, reflex
    path = os.path.join(REC, rec_file)
    key = (rec_file, int(k), os.path.getmtime(path))
    if key in _CANON:
        return list(_CANON[key])
    ev = M._events(path)
    a, b = M._missions(ev, end=False)[int(k)]
    keep, reflex.KILL_MOMENTS = reflex.KILL_MOMENTS, True
    keep2, reflex.KILL_STANDOUT = reflex.KILL_STANDOUT, True
    try:
        m, nt = reflex.Moments(), a
        m.hist = collections.deque()
        for t, e in ev:
            if t < a or t > b or e.data.get("standin"):
                continue
            while nt <= t:
                m.tick(nt)
                nt += 0.1
            m.add(e.kind, dict(e.data), t)
        _CANON[key] = [(float(x - a), n, r) for x, n, r in m.hist]
        return list(_CANON[key])
    finally:
        reflex.KILL_MOMENTS, reflex.KILL_STANDOUT = keep, keep2


# ── one render ─────────────────────────────────────────────────────────────────────────────────────────────
class Recorder:
    """net_director.snippet's trace hook: the render's report, taken while it plays. It does not need snippet to write
    anything (audio=False: no mp3, nothing in review/live_sim). The timeline row is taken right after the player's
    block, where snippet takes its own, with the same expressions; the cue log is snippet's plus the wait, the blend
    length, whether it leads in, and the song's key."""

    def __init__(self, rec_from: float, watch: float = 20.0):
        self.rec_from, self.watch = float(rec_from), float(watch)
        self.rows, self.cues, self.layers = [], [], []
        self.d, self.now, self._row_now, self._cur, self._keys, self._wall = None, None, None, None, {}, time.time()
        self._roles, self._S, self._part_at, self._ND = [], {}, None, None

    def _first(self, d, pl):
        from .. import net_director as ND
        from . import feedback as FB, gpu_routes as GR
        self.d, self._ND, self._S, self._roles, self._part_at = d, ND, GR.struct(), list(FB.ROLES), GR.part_at
        if getattr(d, "_moves_log", None) is None:
            d._moves_log = []                             # the director's own log of its moves (snippet sets it from 2026-12-19 on)
        blk = pl._block

        def _block(frames):
            b = blk(frames)
            self._after(pl)
            return b
        pl._block = _block
        soft = getattr(d, "soft", None)
        if soft is not None:
            pn = soft.play_net

            def _play_net(name, t_):
                r = pn(name, t_)
                if r is not None and t_ >= self.rec_from:
                    mo = soft.m.hist[-1] if soft.m.hist else None
                    self.layers.append({"t": round(t_ - self.rec_from, 1), "move": name, "what": r[0], "in": round(float(r[1]), 2),
                                        "last moment": None if mo is None else [round(t_ - mo[0], 1), mo[1], mo[2]]})
                return r
            soft.play_net = _play_net

    def _key(self, tr):
        if tr is None:
            return None
        if tr.path not in self._keys:
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):
                self._keys[tr.path] = self._ND._known_key(tr)
        return self._keys[tr.path]

    def _part(self, tr, pos):
        """(part, part RUN_INTO_S on): index into feedback.ROLES; -1 nothing playing; -2 not known (the song, or no
        section at that position). The same reading as net_director.snippet's own columns."""
        if tr is None or pos is None:
            return -1, -1
        key = self._key(tr)
        st = self._S.get(key) if key is not None else None

        def one(p):
            sec = self._part_at(st, float(p)) if st is not None else None
            return self._roles.index(sec[2]) if sec is not None and sec[2] in self._roles else -2
        return one(float(pos)), one(float(pos) + RUN_INTO_S)

    def _after(self, pl):
        tr, pos = pl.now_playing(), pl.position()
        self._cur = tr                                    # what plays when the next step decides (snippet's `cur`)
        now = self.now
        if now is None or now < self.rec_from or now == self._row_now:      # one row per step, as snippet's own timeline
            return
        self._row_now = now
        gs = self.d.gs
        g = gs.params.get
        lay_, dr_ = getattr(pl, "_layer_target", 1.0), getattr(pl, "_drums_target", 1.0)
        part, ahead = self._part(tr, pos)
        self.rows.append([round(now - self.rec_from, 2), float(g("foe_20", 0) or 0), float(g("kills_5s", 0) or 0),
                          float(getattr(pl, "_mel_target", 1.0) or 0), float(getattr(pl, "_layer_target", 1.0) or 0),
                          int(gs.intent(now) == "boss" or gs.states.get("music_combat") == "boss"),
                          (1.0 if lay_ is None else float(lay_)) * (1.0 if dr_ is None else float(dr_)), part, ahead])

    def __call__(self, now, d, pl, cue):
        if self.d is None:
            self._first(d, pl)
        self.now = now
        if cue is not None:
            cur, r = self._cur, (cue.route or {})
            self.cues.append({"t": round(now - self.rec_from, 1), "net": d.net_active, "cue": cue.describe()[:140],
                              "reason": cue.reason, "style": cue.style, "fade": cue.fade,
                              "join": r.get("style"), "layered": bool(r.get("layered")),
                              "same_song": cur is not None and cue.track is not None and cue.track.path == cur.path,
                              "action": cue.action, "beat_phase_ms": self._ND._phase_ms(cur, cue), "at": cue.at, "start": cue.start,
                              "title": getattr(cue.track, "title", None),
                              "song_s": round(now - getattr(d, "_song", (None, now))[1], 1),
                              "song_len": round(float(cur.duration), 1) if cur is not None else None,
                              "delay": float(cue.delay), "dur": r.get("dur"), "lead": r.get("lead"), "key": self._key(cue.track)})
        if time.time() - self._wall >= self.watch:        # the game started while it renders: stop, nothing is kept
            self._wall = time.time()
            if game_running():
                raise GameStarted("the game started during the render")

    def report(self) -> dict:
        d = self.d
        soft = getattr(d, "soft", None) if d is not None else None
        hist = list(soft.m.hist) if soft is not None else []
        return {"timeline cols": list(TL_COLS), "timeline": self.rows, "part roles": list(self._roles), "cues": self.cues,
                "layers": self.layers,
                "moments": sorted([{"t": round(x - self.rec_from, 2), "name": n_, "tier": r_} for x, n_, r_ in hist if x >= self.rec_from]
                                  + [{"t": h["t"], "name": "net", "move": h["what"], "delay": h["in"]} for h in self.layers],
                                  key=lambda x: x["t"]),
                "net moves": [{"t": round(x["t"] - self.rec_from, 2), "kind": x["kind"], "name": x["name"], "at": round(x["at"] - self.rec_from, 2),
                               "until": round(x["until"] - self.rec_from, 2)} for x in (getattr(d, "_moves_log", None) or [])
                              if x["t"] >= self.rec_from] if d is not None else []}


def _one(ND, rec_file: str, k: int, a: float, b: float, seed: int, minutes, tmp: str):
    """One mission through snippet with the recorder: (snippet's own result, the recorder, how the dice were seeded, minutes)."""
    import inspect
    import random
    stem = rec_file[:-6]
    mins = (b - a) / 60.0 if minutes is None else min((b - a) / 60.0, float(minutes))
    rec = Recorder(a)
    # the game's own recent-song memory (cache/live/net_recent.json) is neither read nor written: a file that is not there
    ND._NET_RECENT = os.path.join(tmp, f"net_recent_{stem}_m{k}_s{seed}.json")
    kw = {"audio": False, "trace": rec, "recent": os.path.join(tmp, f"first_songs_{stem}_m{k}_s{seed}.json")}
    init, seeded = None, "snippet"
    if "seed" in inspect.signature(ND.snippet).parameters:
        kw["seed"] = int(seed)
    else:                                                 # a director without reseed(): the same three dice, set as it is built
        init, seeded = ND.NetDirector.__init__, "director built"

        def _init(self, *a_, **k_):
            init(self, *a_, **k_)
            self._rng = random.Random(seed)
            self._pick_rng = random.Random(seed + 1)
        ND.NetDirector.__init__ = _init
    try:
        r = ND.snippet(stem, int(k), 0.0, mins, **kw)
    finally:
        if init is not None:
            ND.NetDirector.__init__ = init
    return r, rec, seeded, mins


def split_parts(minutes: list, n: int) -> list:
    """Shares renders out over n processes: for each render, which one plays it. Longest first, each to the one with the least
    to do so far (2026-12-22: the twelve missions run from 13 to 30 minutes)."""
    load, out = [0.0] * n, [0] * len(minutes)
    for i in sorted(range(len(minutes)), key=lambda i: (-minutes[i], i)):
        j = min(range(n), key=lambda q: (load[q], q))
        out[i], load[j] = j, load[j] + minutes[i]
    return out


def render(model: str, seeds=None, only=None, minutes=None, redo: bool = False, quick: bool = False, part=None, label=None) -> dict:
    """The live-path renders of one net -> <root>/<tag>/c_<code>/. One net per process (its switches are read at import).
    Raises GameStarted when Darktide runs (before a render, or within 20 s of it starting during one).
    label = the held-out set (DEFAULT_SET), seeds = other seeds than the set's.
    part = (i, n): only this process's share of the renders (split_parts), so n processes share the work (rounds.scoreboard)."""
    missions, seeds_ = parse_set(label or DEFAULT_SET)
    seeds = seeds_ if seeds is None else seeds
    from .rollout import _cap_card
    _cap_card()                                               # (several side by side: rounds.call_many)
    import shutil
    import tempfile
    clean_env()
    if game_running():
        raise GameStarted("Darktide is running")
    from . import gpu
    free = gpu.free_mb()
    if free is not None and free < MIN_VRAM_MB:
        raise RuntimeError(f"scoreboard: only {free} MB of graphics memory free (a render wants {MIN_VRAM_MB})")
    from . import rollout
    env = rollout.apply_env(model)                        # the net's own switches; raises if its modules are already loaded
    path = env["CONDUCTOR_MODEL"]
    md5 = md5_of(path)
    tag = f"{os.path.splitext(os.path.basename(path))[0]}_{md5[:8]}"
    if quick:
        seeds, minutes, todo = (0,), QUICK_MIN, [("held",) + held_out()[0]]
    else:
        todo = [("held",) + x for x in held_out(missions)] if only in (None, "held") else []
        todo += [("marked",) + x for x in marked()] if only in (None, "marked") else []
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    split = int(ck.get("mark_split") or 0)                # 1: the last share of every marked mission's marks never trained
    del ck
    from .. import net_director as ND
    code, cap = code_hash(), (None if quick else minutes)
    tmp = tempfile.mkdtemp(prefix="scoreboard_")
    out = {"tag": tag, "model": os.path.basename(path), "dir": home(tag, code), "code": code, "rendered": [], "kept": [], "secs": 0.0}
    try:
        with gpu.job("scoreboard " + tag, need_mb=2000):
            nth = -1
            todo = sorted(todo, key=lambda x: x[3] - x[4]) if part else todo                          # (shared out: longest first)
            whose = split_parts([(b - a) / 60.0 for _, _, _, a, b in todo for _ in seeds], part[1]) if part else None
            for kind, rec_file, k, a, b in todo:
                for seed in seeds:
                    nth += 1
                    if part and whose[nth] != part[0]:
                        continue
                    dst = render_path(tag, rec_file[:-6], k, seed, cap, quick, code)
                    if os.path.exists(dst) and not redo:
                        try:
                            if json.load(open(dst, encoding="utf-8")).get("epoch") == RENDER_EPOCH:
                                out["kept"].append(os.path.basename(dst))
                                continue
                        except (OSError, ValueError):
                            pass
                    if game_running():
                        raise GameStarted("Darktide is running")
                    t_w = time.time()
                    r, rec, seeded, mins = _one(ND, rec_file, k, a, b, int(seed), minutes, tmp)
                    body = rec.report()
                    if not body["timeline"]:
                        raise RuntimeError(f"scoreboard: {rec_file} m{k} seed {seed} gave no timeline")
                    rep = {"v": VERSION, "epoch": RENDER_EPOCH, "net": tag, "model": os.path.basename(path), "model_md5": md5,
                           "env": {x: y for x, y in env.items() if x != "CONDUCTOR_MODEL"}, "code": code, "render code": code, "set": kind,
                           "recording": rec_file[:-6], "mission": int(k), "seed": int(seed), "seeded": seeded,
                           "hashseed": os.environ.get("PYTHONHASHSEED"), "span": [float(a), float(a + mins * 60.0)], "t0": 0.0,
                           "minutes": float(mins), "cap": cap, "quick": bool(quick), "mark_split": split,
                           "errors": int(r["errors"]), "missed joins": int(r["missed joins"]),
                           "recorder agrees with snippet": bool(r.get("cues") == len(body["cues"]) and r.get("layers") == len(body["layers"])),
                           **body, "secs": round(time.time() - t_w, 1)}
                    if rep["errors"] >= 3:                # the net failed and was restarted 3+ times: not the net's render
                        rep["invalid"] = True
                    if code_hash() != code:               # (half by one code, half by another: worth nothing)
                        raise RuntimeError("scoreboard: the code that shapes a render changed while it was played: run it again")
                    _dump(rep, dst)
                    out["rendered"].append(os.path.basename(dst))
                    out["secs"] += rep["secs"]
                    print(f"scoreboard {tag}: {os.path.basename(dst)} {mins:.1f} min in {rep['secs']:.0f} s"
                          + (" INVALID (3 errors)" if rep.get("invalid") else ""), file=sys.stderr, flush=True)
                    gpu.release()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out["secs"] = round(out["secs"], 1)
    return out


# ── the measures ───────────────────────────────────────────────────────────────────────────────────────────
def _masks(c: dict) -> dict:
    """The per-tick masks every measure reads, from the timeline columns (goal_check.columns)."""
    from numpy.lib.stride_tricks import sliding_window_view
    t, foe, mel, lay = c["t"], c["foe"], c["mel"], c["lay"]
    n = len(t)
    dt = float(np.median(np.diff(t))) if n > 1 else 0.1
    boss = c["boss"] > 0
    part = None if c["part"] is None else c["part"].astype(np.int64)
    ahead = None if c["ahead"] is None else c["ahead"].astype(np.int64)
    silent = (mel < SILENT) & (lay < SILENT)
    if part is not None:
        silent = silent | (part == -1)
    i = np.arange(n)
    lo = np.maximum(0, i - max(1, int(round(CROWD_S / dt))))            # the CROWD_S before this tick (feedback.flags)
    cs = np.concatenate([[0.0], np.cumsum(foe)])
    need_big = boss | ((cs[i] - cs[lo]) / np.maximum(1, i - lo) >= CROWD_N)
    w = max(1, int(round(LULL_S / dt)))
    mx = sliding_window_view(np.concatenate([np.full(w, -np.inf), foe]), w + 1).max(1)   # this tick and the LULL_S before
    lull = ~boss & (mx <= LULL_N) & ~need_big
    fit_of = lambda p: np.where(need_big, p >= 4, np.where(lull, (p >= 0) & (p < 3), p >= 0))
    low = np.minimum(mel, lay) if c["drums"] is None else np.minimum(np.minimum(mel, lay), c["drums"])
    return {"n": n, "dt": dt, "boss": boss, "part": part, "ahead": ahead, "silent": silent, "need_big": need_big, "lull": lull,
            "fit_of": fit_of, "low": low}


def asked_for(a, q, t, part, need_big, lull, sw_t, not_fit) -> bool:
    """Did the crowd ask for this switch (cue q, heard at a)? The music did not fit it - for most of the 2 s before, or the part
    12 s on would not (not_fit), or not at the switch itself: the crowd may have changed a second ago - and the part the
    switch lands on does (at the end of a blend that leads in; just before the next switch when that comes first)."""
    if part is None:
        return False
    fit = lambda p, i: bool(p >= 4 if need_big[i] else 0 <= p < 3 if lull[i] else p >= 0)
    at = lambda x: int(min(len(t) - 1, max(0, np.searchsorted(t, x))))
    i = at(a)
    was = int(part[max(0, i - 1)])
    if not (not_fit(a) or (was >= 0 and not fit(was, i))):
        return False
    later = sw_t[sw_t > a + 1e-6]
    land = float(a) + (float(q.get("dur") or 0.0) if q.get("lead") else 0.0) + 0.3
    j = at(land) if not len(later) or land < later.min() else max(i, at(later.min()) - 1)
    return fit(int(part[j]), j)


_FIGHTS: dict = {}


def _engaged(rep: dict, t):
    """Is the player in a fight at each time t of a render (nn/fight.engaged on the recording's own kills and attack intensity);
    None when the render does not say which recording it is."""
    if not rep.get("recording") or not rep.get("span"):
        return None
    key = (rep["recording"], *rep["span"])
    if key not in _FIGHTS:
        from . import ear_gate as EG, fight as FT
        p = os.path.join(HERE, "recordings", rep["recording"] + ".jsonl")
        if not os.path.exists(p):
            return None
        ts, s, _ = EG.signals(p, float(rep["span"][0]) - 5.0, float(rep["span"][1]) + 5.0, 0.2)
        from . import clash as CL
        _FIGHTS[key] = ts - float(rep["span"][0]), CL.engaged_at(rep["recording"] + ".jsonl", ts) if CL.ON else FT.engaged(ts, s["kills_5s"], s["player_attack_intensity"])
    ts, e = _FIGHTS[key]
    return e[np.clip(np.searchsorted(ts, np.asarray(t) - float(rep.get("t0") or 0.0), side="right") - 1, 0, len(ts) - 1)]


def _measure(rep: dict, moments, marks=None, tracks=None):
    """measures() and what it counted on the way."""
    from . import goal_check as GC
    from ..reflex import PRIO
    c = GC.columns(rep)
    t, foe = c["t"], c["foe"]
    if t is None or len(t) < 2:
        raise ValueError("scoreboard: this render has no timeline")
    k = _masks(c)
    n, dt, boss, part, ahead, silent, need_big, lull = (k[x] for x in ("n", "dt", "boss", "part", "ahead", "silent", "need_big", "lull"))
    t0, t_end = float(t[0]), float(t[-1])
    nb = max(1, int(np.ceil((t_end - t0 + dt) / BLOCK_S - 1e-9)))
    bi = np.minimum(((t - t0) // BLOCK_S).astype(np.int64), nb - 1)
    tb = lambda mask: np.bincount(bi, np.asarray(mask, np.float64), nb)

    def eb(times, w=None):                                # events -> blocks
        times = np.asarray(times, np.float64)
        if not len(times):
            return np.zeros(nb)
        j = np.clip(((times - t0) // BLOCK_S).astype(np.int64), 0, nb - 1)
        return np.bincount(j, None if w is None else np.asarray(w, np.float64), nb).astype(np.float64)
    at = lambda a: int(min(n - 1, max(0, np.searchsorted(t, a))))
    # what is judged: not the mission end (its own rules: nn/mission_end.check); silence inside a "no music" mark is wanted
    judged = np.ones(n, bool)
    for e in rep.get("mission end") or []:
        if e.get("victory") is not None:
            judged &= t < float(e["victory"])
    nomusic = np.zeros(n, bool)
    for m in marks or []:
        if m["kind"] == "nothing":
            nomusic |= (t >= float(m["t"])) & (t <= float(m.get("t_end") or m["t"]))
    quiet_ok = lull | nomusic                             # where all music out is fine (decision 1: a real lull)
    out = {}
    # fit: the playing part against the crowd. Silence in a real lull is neither a fit nor a miss.
    if part is not None:
        fits = k["fit_of"](part)
        if c.get("heard") is not None:                     # 2026-12-21: during a blend, what is heard (old and new song part
            h_ = c["heard"].astype(np.int64)               # together), not the incoming part alone
            fits = np.where(h_ >= 0, np.where(need_big, h_ == 2, np.where(lull, (h_ == 0) | (h_ == 1) & (part == 2), True)), fits)
        den = ((part >= 0) | silent) & judged
        out["fit"] = (tb(fits & ~silent & den), tb(den & ~(silent & quiet_ok)))
        out["fit_literal"] = (tb(fits & ~silent & den), tb(den))
        misfit = ((part >= 0) & ~fits & ~silent) | (silent & ~quiet_ok)
    else:
        out["fit"] = out["fit_literal"] = (np.zeros(nb), np.zeros(nb))
        misfit = silent & ~quiet_ok
    out["fit_fight"] = (np.zeros(nb), np.zeros(nb))
    eng = _engaged(rep, t) if part is not None else None
    if eng is not None:                                   # a boss, or a fight with enemies near: horde / peak; near and no fight yet:
        from .fight import NEAR                            # build / skirmish; else anything calmer than a horde (as ear_gate.wanted)
        near = foe >= NEAR
        ok = np.where(boss | eng & near, part >= 4, np.where(near, (part == 2) | (part == 3), part < 4))
        den = ((part >= 0) | silent) & judged
        out["fit_fight"] = (tb(ok & ~silent & den), tb(den & ~(silent & quiet_ok)))
    sj = judged & ~nomusic
    out["silence"] = (tb(silent & sj), tb(sj))
    out["silence_bad"] = (tb(silent & ~lull & sj), tb(sj))
    out["silence_crowd"] = (tb(silent & need_big & sj), tb(sj))
    # the moments that count, and the window an answer to each may fall in (goal_check.check's)
    tiered = GC.recount([(float(x[0]), str(x[1]), str(x[2])) for x in moments or []], t, foe)   # 2026-12-21: hordes from the count
    listed = sorted([x for x in tiered if x[2] in ("major", "medium")])
    size = [(GC.TIER_RANK[x[2]], PRIO.get(x[1].split(" ")[0] if x[1].startswith("crowd") else x[1], 5)) for x in listed]
    bars = GC.Bars(rep.get("cues") or [], tracks)
    switch = [q for q in rep.get("cues") or [] if q.get("net") and q.get("action", "play") == "play"]
    sw_t = np.array([float(q["t"]) + GC._wait(q) for q in switch], np.float64)
    layers = rep.get("layers") or []
    lay_t = np.array([float(L["t"]) + float(L.get("in") or 0.0) for L in layers], np.float64)

    def _lands(s):
        try:
            return float(s.split("lands in ")[1].split(" s")[0])
        except (IndexError, ValueError):
            return 0.0
    # build-drop answers: a riser from where it starts to where it lands; a switch into a build / drop over its blend
    builds = [(a, a + _lands(str(L.get("what") or ""))) for a, L in zip(lay_t, layers) if "riser" in str(L.get("what") or L.get("move") or "")]
    for q, a in zip(switch, sw_t):
        if any(w in str(q.get("reason", "")) for w in ("build", "riser", "drop")) or "[build/" in str(q.get("cue", "")) \
                or "/drop " in str(q.get("cue", "")):
            builds.append((a, a + float((q.get("dur") if q.get("lead") and q.get("dur") else q.get("fade")) or 0.0)))
    b0 = np.array([b[0] for b in builds], np.float64)
    lt = np.array([x[0] for x in listed], np.float64)
    lo, hi = lt.copy(), np.array([bars.due(x[0]) + GC.BAR_TOL for x in listed], np.float64)
    drop = np.zeros(len(listed), bool)                    # a first horde after calm with a build: build, then drop
    for i, x in enumerate(listed):
        if x[1] in ("crowd", "horde") and x[2] == "major" and len(b0) and ((b0 >= x[0] - GC.BUILD_S) & (b0 <= x[0] + GC.BUILD_S)).any():
            lo[i], hi[i], drop[i] = x[0] - GC.BUILD_S, max(bars.next(x[0]), x[0] + GC.BUILD_S) + GC.BAR_TOL, True
    has_moment = lambda a: bool(len(lt) and ((lo - 0.5 <= a) & (a <= lt + MOMENT_BACK_S)).any())

    def owner(a):
        q = np.flatnonzero((lo - 0.5 <= a) & (a <= hi)) if len(lt) else []
        return max(q, key=lambda i: size[i]) if len(q) else None

    def excused(mask, extra=None):
        """Turn-downs of 2 bars or less that answer a listed moment (or `extra`): a remix, not "turned down"."""
        ex = np.zeros(n, bool)
        for a, b in GC._runs(mask):
            ta, tz = float(t[a]), float(t[b - 1]) + dt
            if tz - ta > GC.REMIX_BARS * bars.bar(ta) + GC.BAR_TOL:
                continue
            if (len(lt) and ((lo - 0.5 <= ta) & (ta <= hi)).any()) or (extra is not None and extra(ta, tz)):
                ex[a:b] = True
        return ex
    # the moves, each at the time it is heard
    down = k["low"] < DOWN
    runs = [(a, b) for a, b in GC._runs(down) if a > 0]
    is_rest = [bool(silent[a:b].mean() >= 0.5) for a, b in runs]
    remix_t = np.array([float(t[a]) for (a, _), r in zip(runs, is_rest) if not r], np.float64)
    rest_t = np.array([float(t[a]) for (a, _), r in zip(runs, is_rest) if r], np.float64)
    moves = sorted([(float(a), "switch", q) for a, q in zip(sw_t, switch)] + [(float(a), "layer", None) for a in lay_t]
                   + [(float(a), "remix", None) for a in remix_t] + [(float(a), "rest", None) for a in rest_t], key=lambda m: m[0])
    moves = [m for m in moves if t0 <= m[0] <= t_end + dt and judged[at(m[0])]]
    cm = np.concatenate([[0.0], np.cumsum(misfit)])
    if part is not None and ahead is not None:            # the part RUN_INTO_S on would not fit: leaving before it is justified
        fa = np.where(need_big, ahead >= 4, np.where(lull, (ahead >= 0) & (ahead < 3), True))
        ca = np.concatenate([[0.0], np.cumsum((part >= 0) & (ahead >= 0) & ~fa)])
    else:
        ca = None

    def mostly(cum, a):                                   # true for most of the MISFIT_S before a
        i1, i0 = int(np.searchsorted(t, a)), int(np.searchsorted(t, a - MISFIT_S))
        return i1 > i0 and (cum[i1] - cum[i0]) / (i1 - i0) > 0.5
    stuck = GC.stuck_test(rep)
    due = lambda q: bool(q is not None and not q.get("same_song") and (q.get("song_len") and q.get("song_s") is not None
                         and q["song_s"] >= DUE * q["song_len"] or stuck(q)))
    strict = [not has_moment(a) for a, _, _ in moves]
    idle = [s and not (mostly(cm, a) or (ca is not None and mostly(ca, a)) or due(q) or (kind == "rest" and bool(quiet_ok[at(a)])))
            for s, (a, kind, q) in zip(strict, moves)]
    mt = np.array([m[0] for m in moves], np.float64)
    mins = tb(judged) * dt / 60.0
    out["fidget"] = (eb(mt[np.array(idle, bool)] if len(mt) else []), mins)
    out["fidget_strict"] = (eb(mt[np.array(strict, bool)] if len(mt) else []), mins)
    # whole: something turned down with no moment in the 10 s before; a remix of 2 bars or less answering one is whole;
    # all music out where that is fine is the silence rows' business
    if len(lt):
        j = np.searchsorted(lt, t, side="right") - 1
        near = (j >= 0) & (t - lt[np.clip(j, 0, len(lt) - 1)] <= MOMENT_BACK_S)
    else:
        near = np.zeros(n, bool)
    out["whole"] = (tb(down & ~excused(down) & ~near & ~(silent & quiet_ok) & judged), tb(judged))
    # once: counted moments answered by the next bar and not answered again. Answers = switches, layers / inserts and
    # turn-downs that are not the music going out. A moment within 8 s after an answer to a bigger or equal one is let go.
    # A second switch the crowd asked for (the music did not fit it, and does after) is not "again" (2026-12-22 user).
    not_fit = lambda a: mostly(cm, a) or (ca is not None and mostly(ca, a))
    wanted = {float(a) for a, q in zip(sw_t, switch) if asked_for(a, q, t, part, need_big, lull, sw_t, not_fit)}
    wanted -= set(lay_t.tolist()) | set(remix_t.tolist())     # (a hit or a turn-down at the same time is still one more)
    ans = np.sort(np.concatenate([sw_t, lay_t, remix_t]))
    mo_t, got, once, done, let_go = [], [], [], [], 0
    for i, x in enumerate(listed):
        if not (t0 <= x[0] <= t_end) or not judged[at(x[0])]:
            continue
        if any(listed[p][0] <= x[0] <= a + GC.PILE_S and size[p] >= size[i] for p, a in done):
            let_go += 1
            continue
        hit = ans[(ans >= lo[i]) & (ans <= hi[i])]
        one = False
        if len(hit):
            end = hi[i] if drop[i] else float(hit[0])     # a build and its drop are one answer
            again = [a for a in ans[(ans > end + 1e-6) & (ans <= end + GC.PILE_S)]
                     if float(a) not in wanted and not (lambda o: o is not None and o != i and size[o] > size[i])(owner(a))]
            one = not again
            done.append((i, float(hit[0])))
        mo_t.append(x[0])
        got.append(float(len(hit) > 0))
        once.append(float(one))
    out["once"] = (eb(mo_t, once), eb(mo_t))
    out["answered"] = (eb(mo_t, got), eb(mo_t))
    # marks: answered by the 2026-12-19 rule minus the same moves shifted in time (nn/mark_check.above_chance)
    out["marks"] = out["marks_seen"] = (np.zeros(nb), np.zeros(nb))
    n_marks = 0
    if marks:
        from . import mark_check as MC
        arr = MC.arrivals(rep)
        _, _, df = MC.above_chance(marks, arr, arr["silent"], bars, t, foe)
        okm = np.isfinite(df)
        seen = np.array([bool(m.get("seen")) for m in marks], bool)
        mk_t = np.array([float(m["t"]) for m in marks], np.float64)
        n_marks = int(okm.sum())
        out["marks"] = (eb(mk_t[okm & ~seen], df[okm & ~seen]), eb(mk_t[okm & ~seen]))
        out["marks_seen"] = (eb(mk_t[okm & seen], df[okm & seen]), eb(mk_t[okm & seen]))
    # switches: plain quick fades / cuts; on the beat
    js = np.array([judged[at(a)] for a in sw_t], bool) if len(sw_t) else np.zeros(0, bool)
    plain = np.array([(q.get("join") in (None, "cut")) and (q.get("fade") or 0) <= 0.5 for q in switch], bool)
    loop = np.array([GC.stays_same_cue(q, t, boss) or GC.rescue_hop(rep.get("cues") or [], q, t, foe, boss) for q in switch], bool)   # 2026-12-21: a jump that stays at the same
    if len(loop):                                                             # intensity is not counted (docs/goals.md G4)
        js = js & ~loop
    out["plain"] = (eb(sw_t[js & plain] if len(sw_t) else []), eb(sw_t[js] if len(sw_t) else []))
    if len(loop):
        js = np.array([judged[at(a)] for a in sw_t], bool)
    ph = np.array([np.nan if q.get("beat_phase_ms") is None else float(q["beat_phase_ms"]) for q in switch], np.float64)
    hp = js & np.isfinite(ph) if len(sw_t) else js
    out["onbeat"] = (eb(sw_t[hp & (ph <= 30)] if len(sw_t) else []), eb(sw_t[hp] if len(sw_t) else []))
    # hits: pieces of the song laid on top and short inserts, a minute; stacked: the share within 8 s of the one before,
    # unless it answers a bigger moment than that one did
    hh = [float(x) for x in np.sort(lay_t) if t0 <= x <= t_end + dt and judged[at(x)]]
    ow = [owner(x) for x in hh]
    st_ = [bool(i and hh[i] - hh[i - 1] < GC.PILE_S and not (ow[i] is not None and (ow[i - 1] is None or size[ow[i]] > size[ow[i - 1]])))
           for i in range(len(hh))]
    out["hits"] = (eb(hh), mins)
    out["stacked"] = (eb(hh, st_), eb(hh))
    # boss: everything up while a boss is alive (drums too, when logged); turn-downs of 2 bars or less inside a build /
    # drop or answering a moment are not counted (as G8 does today)
    bb = boss & judged
    in_build = lambda ta, tz: any(x0 - 0.5 <= ta <= x1 + GC.REMIX_BARS * bars.bar(ta) for x0, x1 in builds)
    full = k["low"] >= FULL
    out["boss"] = (tb((full | excused(~full, in_build)) & bb), tb(bb)) if bb.any() else (np.zeros(nb), np.zeros(nb))
    info = {"needless at": [round(float(x), 2) for x in mt[np.array(idle, bool)]] if len(mt) else [],       # (nn/clash_score.py)
            "judged until": float(t[judged][-1]) if judged.any() else 0.0, "blocks": nb, "minutes": round(float(mins.sum()), 2), "moves": len(moves), "switches": len(switch), "layers": len(layers),
            "remixes": int(len(remix_t)), "rests": int(len(rest_t)), "listed moments": len(listed), "counted moments": len(mo_t),
            "let go in a pile-up": let_go, "marks judged": n_marks, "bars known": bars.known, "bar segs": len(bars.segs),
            "time within 10 s after a listed moment": round(float(near[judged].mean()), 3) if judged.any() else None,
            "part logged": part is not None, "drums logged": c["drums"] is not None, "part ahead logged": ahead is not None}
    return {key: (np.asarray(out[key][0], np.float64), np.asarray(out[key][1], np.float64)) for key in KEYS}, info


def measures(rep: dict, moments, marks=None, tracks=None) -> dict:
    """{measure: (num, den)} per 60 s block of one render; a measure's value is sum(num) / sum(den).

    rep      a render report: "timeline" with "timeline cols" (found by name), "cues", "layers"
    moments  [(render seconds, name, tier)]: canon_moments() of the mission (every tier; the listed ones are major and
             medium plus a crowd growing / shrinking by 12+ within 4 s, as goal_check)
    marks    nn/mark_check.rows_of() of the mission's marks, or None
    tracks   title -> library Track for the bar grid (default: the cached library)

    Per tick: silent = melody and drums + bass both out, or nothing playing. crowd = a boss, or 8+ near on average over
    the 4 s before. lull = no boss, 3 or fewer near for the whole last 10 s. The part fits = horde / peak part in a
    crowd; calm part, bridge or build-up in a lull; any known part in between.

      fit            part fits, not silent                / ticks with a known part or silent, less silent-in-a-lull
      fit_literal    the same                             / ticks with a known part or silent
      silence        silent                               / ticks (outside "no music" marks and the mission end)
      silence_bad    silent, not a lull                   / ticks
      silence_crowd  silent with a crowd or boss          / ticks
      fidget         moves with nothing to justify them   / minutes.  Justified: a major / medium moment in the 10 s
                     before (4 s after, for a first horde's build); the part did not fit for most of the 2 s before; the
                     part 12 s on would not fit; a song change from 80 % of the song's length, or away from a stuck song
                     (goal_check.stuck_test); the music going out in a real lull. Moves = switches, layers / inserts, and the start of every turn-down.
      fidget_strict  moves with no moment before them     / minutes
      whole          turned-down ticks with no moment in the 10 s before, not counting remixes of 2 bars or less that
                     answer a moment, nor all music out in a real lull    / ticks
      once           counted moments answered by the next bar (Bars.due) and not again within 8 s (a second answer that
                     belongs to a different, bigger moment, or a switch the crowd asked for, is not "again")   / counted moments
      answered       counted moments answered by the next bar              / counted moments
      marks          credit minus chance of the marks training never saw   / those marks;   marks_seen: the others
      plain          switches with no join (or "cut") and a fade of 0.5 s or less   / switches
      onbeat         switches within 30 ms of phase                         / switches with a phase
      fit_fight      as fit, by the fight the player is in instead of the number near (the listening rounds of 2026-12-25)
      boss           boss-alive ticks with drums, bass and melody at 90 %+ (or a short remix as G8 allows)   / boss ticks
    """
    return _measure(rep, moments, marks, tracks)[0]


def counts(rep: dict, tracks=None) -> dict:
    """What the ticks count rather than measure: G6's song changes (goal_check.song_changes) and the joins missed."""
    from . import goal_check as GC
    sc = GC.song_changes(rep, tracks)
    return {"renders": 1, "song changes": sc["song changes"], "cut short": sc["cut short"], "left early": sc["left early"],
            "overstayed": sc["overstayed"], "ends over": int(sc["end over"] is not None and sc["end over"] > 30),
            "missed joins": int(rep.get("missed joins", 0) or 0), "errors": int(rep.get("errors", 0) or 0)}


def stays(rep: dict) -> dict:
    """What no measure sees (2026-12-22 audit, sound): is the music stuck? From the cues of one render, information only.
    {"stays": [{"title", "t0", "s", "inside"}]: every stay on a song, how long, and the longest unbroken time in it within one
    stretch of the song (nn/loops.py: STRETCH_S; a song that just plays on gives about STRETCH_S); "time s" with a song
    playing, "stuck s" of it past STUCK_S in one stretch: the user wants another song at that intensity then;
    "own builds": the net's moves to a build-up / bridge of the song itself, "left early": how many of them are followed by
    another of the net's moves heard within LEFT_S of being heard}."""
    from . import goal_check as GC, loops as LP
    ts, keys, _, sec = GC.went_round(rep)
    step, runs = float(ts[1] - ts[0]) if len(ts) > 1 else 0.5, []
    cs = [c for c in rep.get("cues") or [] if c.get("action", "play") == "play"]
    title = {c.get("key") or GC._title(c): GC._title(c) for c in cs}
    for a, k, s in zip(ts, keys, sec):
        if k is None:
            continue
        if not runs or runs[-1]["key"] != k:
            runs.append({"key": k, "title": title.get(k), "t0": float(a), "s": 0.0, "inside": 0.0})
        runs[-1]["s"] += step
        runs[-1]["inside"] = max(runs[-1]["inside"], float(s))
    net = sorted([(float(c["t"]) + GC._wait(c), str(c.get("reason", ""))) for c in cs if c.get("net")])
    own = [i for i, (_, why) in enumerate(net) if "own_build" in why]
    known = np.array([k is not None for k in keys], bool)
    return {"stays": [{n: x[n] for n in ("title", "t0", "s", "inside")} for x in runs], "time s": float(known.sum()) * step,
            "stuck s": float((known & (sec >= LP.STUCK_S)).sum()) * step, "blends": _mix(cs),
            "own builds": len(own), "left early": sum(i + 1 < len(net) and net[i + 1][0] - net[i][0] <= LEFT_S for i in own)}


def _mix(cues) -> dict:
    from .more_blends import mix
    return mix(cues)


def stays_of(per: dict) -> dict:
    """The board's summary of stays() over the held-out renders ({"<recording>_m<k>_s<seed>": stays(rep)})."""
    from .loops import STRETCH_S, STUCK_S
    all_ = [(x["inside"], n, x) for n, q in per.items() for x in q["stays"]]
    v = np.array([x[0] for x in all_], np.float64)
    top = max(all_, key=lambda x: x[0]) if all_ else None
    time_s = sum(q["time s"] for q in per.values())
    kinds = {}
    for q in per.values():
        for k, n in (q.get("blends") or {}).items():
            kinds[k] = kinds.get(k, 0) + n
    return {"blends": kinds, "stretch s": STRETCH_S, "stuck after s": STUCK_S, "stays": len(all_), "median s": float(np.median(v)) if len(v) else None,
            "longest s": top[0] if top else None, "longest in": f"{top[2]['title']} ({top[1]}, from {top[2]['t0']:.0f} s)" if top else None,
            "stuck stays": int((v >= STUCK_S).sum()), "stuck share": sum(q["stuck s"] for q in per.values()) / time_s if time_s else None,
            "own builds": sum(q["own builds"] for q in per.values()), "left early": sum(q["left early"] for q in per.values()), "early s": LEFT_S}


def ticks(board: dict) -> dict:
    """goal_check.ticks() of a board plus the information lines only a board has (stays)."""
    from . import goal_check as GC
    out, x = GC.ticks(board), board.get("stays")
    if x and x["stays"]:
        out["info"]["stuck in one stretch of a song"] = {"measured":
            f"{100 * x['stuck share']:.1f} % of the time past {x['stuck after s']:g} s inside one {x['stretch s']:g} s stretch of a song "
            f"({x['stuck stays']} of {x['stays']} stays; another song at that intensity is wanted there); longest {x['longest s']:.0f} s, "
            f"{x['longest in']}; middle value {x['median s']:.0f} s"}
    if x and x.get("blends"):                                # 2026-12-25: is one blend the answer to everything? (information: sound first)
        n_, top = sum(x["blends"].values()), sorted(x["blends"].items(), key=lambda q: -q[1])
        out["info"]["the blend used most"] = {"measured": f"{top[0][0]}: {100 * top[0][1] / n_:.0f} % of {n_} switches; then "
                                              + ", ".join(f"{k} {100 * v / n_:.0f} %" for k, v in top[1:6])}
    if x and x["own builds"]:
        out["info"]["build-ups left again"] = {"measured": f"{100 * x['left early'] / x['own builds']:.0f} % of the net's own build-ups / bridges "
                                               f"left within {x['early s']:g} s ({x['left early']} of {x['own builds']})"}
    return out


# ── intervals ──────────────────────────────────────────────────────────────────────────────────────────────
def _vseed(tag) -> int:
    import zlib
    return zlib.crc32(str(tag).encode()) & 0x7FFFFFFF


def _whole(S: dict):
    """The missions (strata) resampled whole: the held-out ones from MISSIONS_MIN on, else None (their minutes and seeds)."""
    held = [i for i, kd in enumerate(S["kinds"]) if kd == "held"]
    return held if len(held) >= MISSIONS_MIN else None


def _resample(Xs, strata, B: int = BOOT, seed: int = 0, vseeds=None, device: str = "cpu", whole=None) -> list:
    """The block bootstrap, batched. Xs: arrays [measures, blocks, seeds, 2 (num, den)] of nets scored on the SAME blocks;
    strata: the mission of every block (blocks grouped by mission). Every replicate draws the blocks again inside each
    mission (one draw, shared by all nets: they are paired on time) and each net's seeds again (its own draw).
    whole (2026-12-22, _whole()): these missions are drawn as a whole instead, one draw for all nets, and the seeds stay as
    they are: how the nets differ from mission to mission is then in the interval, and the dice with it.
    -> [(value [K], replicates [K, B])] per net, torch float64 on `device`; nan where a measure has nothing to count."""
    import torch
    st = torch.as_tensor(np.asarray(strata, np.int64), device=device)
    NB = int(st.numel())
    if NB and bool((st[1:] < st[:-1]).any()):
        raise ValueError("scoreboard: blocks must be grouped by mission")
    f8 = dict(dtype=torch.float64, device=device)
    size = torch.bincount(st) if NB else torch.zeros(0, dtype=torch.long, device=device)
    start = torch.cumsum(size, 0) - size
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    u = torch.rand(B, NB, generator=g, **f8)
    pick = start[st][None, :] + torch.minimum(torch.floor(u * size[st][None, :]).long(), (size[st] - 1)[None, :])
    W = torch.zeros(B, NB, **f8).scatter_add_(1, pick, torch.ones(B, NB, **f8))          # how often each block was drawn
    if whole:
        wt = torch.as_tensor(whole, device=device)
        draw = wt[torch.randint(len(whole), (B, len(whole)), generator=g, device=device)]
        C = torch.zeros(B, int(size.numel()), **f8).scatter_add_(1, draw, torch.ones(B, len(whole), **f8))
        W = torch.where(torch.isin(st, wt)[None, :], C[:, st], W)
    nan = float("nan")
    ratio = lambda num, den: torch.where(den > 0, num / torch.where(den > 0, den, torch.ones_like(den)), torch.full_like(den, nan))
    out = []
    for j, X in enumerate(Xs):
        X = torch.as_tensor(np.asarray(X, np.float64), **f8)
        S = int(X.shape[2])
        gv = torch.Generator(device=device)
        gv.manual_seed(int(seed if vseeds is None else vseeds[j]))
        si = torch.randint(S, (B, S), generator=gv, device=device)
        V = torch.zeros(B, S, **f8).scatter_add_(1, si, torch.ones(B, S, **f8))          # how often each seed was drawn
        if whole:
            V = torch.ones(B, S, **f8)
        stat = torch.einsum("kbsc,bs->kbc", torch.einsum("knsc,bn->kbsc", X, W), V)      # [K, B, 2]
        tot = X.sum((1, 2))
        out.append((ratio(tot[:, 0], tot[:, 1]), ratio(stat[..., 0], stat[..., 1])))
    return out


def _ci(rep_):
    import torch
    q = torch.nanquantile(rep_, torch.tensor([0.025, 0.975], dtype=rep_.dtype, device=rep_.device), dim=1)
    return q[0], q[1]


def _np(x) -> np.ndarray:
    return x.detach().cpu().numpy()


def boot(X, strata, B: int = BOOT, seed: int = 0, device: str = "cpu", vseed=None, whole=None):
    """(value, lo, hi) per measure, numpy [K]: the plain ratio and its 95 % interval (2.5 / 97.5 percentiles of the
    bootstrap). nan = nothing to count."""
    (val, reps), = _resample([X], strata, B, seed, None if vseed is None else [vseed], device, whole)
    lo, hi = _ci(reps)
    return _np(val), _np(lo), _np(hi)


def boot2(Xa, Xb, strata, B: int = BOOT, seed: int = 0, device: str = "cpu", vseeds=None, whole=None) -> dict:
    """Two nets on the same blocks: {"a": (value, lo, hi), "b": ..., "diff": (b - a, lo, hi)}. The blocks are drawn
    once for both (paired), the seeds for each on its own."""
    (va, ra), (vb, rb) = _resample([Xa, Xb], strata, B, seed, vseeds, device, whole)
    la, ha = _ci(ra)
    lb, hb = _ci(rb)
    ld, hd = _ci(rb - ra)
    return {"a": (_np(va), _np(la), _np(ha)), "b": (_np(vb), _np(lb), _np(hb)), "diff": (_np(vb - va), _np(ld), _np(hd))}


def perm_test(Xa, Xb, strata, limit: int = PERM_MAX, seed: int = 0) -> dict:
    """Would a difference this large turn up if the two nets were the same? Xa, Xb: [measures, blocks, seeds, 2] on the same
    blocks. If they were, it would not matter which net a render came from: whole renders are swapped between the nets
    inside each mission (minutes of one render hang together, so never single blocks), or, from MISSIONS_MIN missions on,
    all renders of a mission at once (then the answer also holds for missions not in the set). Every way to swap when there
    are at most `limit`, else that many drawn.
    -> {"diff": b - a [K], "p": two-sided [K] (nan = nothing to count), "unit", "ways", "floor": the smallest p there can be}."""
    import itertools
    import math
    Xa, Xb, strata = np.asarray(Xa, np.float64), np.asarray(Xb, np.float64), np.asarray(strata)
    ids, S = np.unique(strata), Xa.shape[2]
    if Xb.shape != Xa.shape:
        raise ValueError("scoreboard: the paired test wants the same blocks and as many seeds from both nets")
    whole = len(ids) >= MISSIONS_MIN
    opts = []                                             # per mission: [ways, K, 2], what net a's side adds up to
    for m in ids:
        q = strata == m
        rs = np.concatenate([Xa[:, q].sum(1), Xb[:, q].sum(1)], 1).transpose(1, 0, 2)          # [2 S renders, K, 2]
        ways = [tuple(range(S)), tuple(range(S, 2 * S))] if whole else list(itertools.combinations(range(2 * S), S))
        opts.append(np.stack([rs[list(w)].sum(0) for w in ways]))
    tot = Xa.sum((1, 2)) + Xb.sum((1, 2))                 # [K, 2]
    n = math.prod(len(o) for o in opts)
    if n <= limit:
        side = np.zeros((1,) + tot.shape)
        for o in opts:
            side = (side[:, None] + o[None]).reshape((-1,) + tot.shape)
    else:
        rng = np.random.default_rng(seed)
        side = sum(o[rng.integers(0, len(o), limit)] for o in opts)

    def diff(a):
        b = tot - a
        with np.errstate(divide="ignore", invalid="ignore"):
            return b[..., 0] / b[..., 1] - a[..., 0] / a[..., 1]
    obs, d = diff(Xa.sum((1, 2))), diff(side)
    with np.errstate(invalid="ignore"):
        hit = ~(np.abs(d) < np.abs(obs) - 1e-9)           # (a swap that leaves one side nothing to count speaks for "the same")
    p = hit.mean(0) if n <= limit else (1 + hit.sum(0)) / (1 + limit)
    return {"diff": obs, "p": np.where(np.isfinite(obs), p, np.nan), "unit": "missions" if whole else "renders", "ways": n,
            "floor": 2.0 / n if n <= limit else 1.0 / (1 + limit)}


_f = lambda x: None if x is None or not np.isfinite(x) else float(x)


def _ratio(x) -> float | None:
    """sum(num) / sum(den) over everything in x[..., 2]; None when there is nothing to count."""
    num, den = float(np.asarray(x)[..., 0].sum()), float(np.asarray(x)[..., 1].sum())
    return num / den if den > 0 else None


def _auto_device() -> str:
    """The GPU when this process is already a GPU job, else the CPU: a one-render check does not spin a card up."""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() and torch.cuda.is_initialized() else "cpu"
    except Exception:
        return "cpu"


# ── boards ─────────────────────────────────────────────────────────────────────────────────────────────────
def board_of_render(rep: dict, tracks=None, B: int = BOOT, device=None) -> dict:
    """One render as a board (goal_check.check with CONDUCTOR_CHECKS_1219=1): its measures with intervals from its own
    60 s blocks, one seed. The mission's canonical moments when its recording is found, else the render's own."""
    from . import goal_check as GC, mark_check as MC
    c = GC.columns(rep)
    notes, moments, rows = ["one render, one seed: the intervals come from its own minutes only"], None, None
    rec_file = MC.resolve(str(rep["recording"])) if rep.get("recording") else None
    k = rep.get("mission")
    if rec_file is not None and k is not None:
        try:
            start = _info(rec_file)["spans"][int(k)][0] + float(rep.get("t0") or 0.0)   # the render's start, recording clock
            off = float(rep.get("t0") or 0.0)
            moments = [(x - off, nm, tr) for x, nm, tr in canon_moments(rec_file, int(k))]
            ms = _marks_of(rec_file, int(k))
            rows = MC.rows_of(ms, start, c["t"], c["foe"]) if ms else None
            if (rec_file[:-6], int(k)) not in HELD12:
                notes.append("this mission is not one of the held-out missions: a net may have trained on it")
        except Exception as e:
            notes.append(f"the recording could not be read ({type(e).__name__}: {e})")
            moments = None
    if moments is None:
        moments = GC.tiered_of(rep.get("moments"))
        notes.append("the recording was not found: the render's own logged moments are used")
    meas, info = _measure(rep, moments, rows, tracks)
    X = np.stack([np.stack(meas[key], -1) for key in KEYS])[:, :, None, :]               # [K, blocks, 1, 2]
    val, lo, hi = boot(X, np.zeros(X.shape[1], np.int64), B, 0, device or _auto_device())
    if c["part"] is None:
        notes.append("part / drums not logged in this render")
    return {"v": VERSION, "render": os.path.basename(str(rep.get("mp3") or rep.get("recording") or "render")), "quick": False,
            "missions": [f"{rep.get('recording')}_m{rep.get('mission')}"], "seeds": [rep.get("seed")],
            "minutes": round(info["minutes"], 1),
            "measures": {key: {"value": _f(val[i]), "lo": _f(lo[i]), "hi": _f(hi[i]), "n": float(X[i, :, :, 1].sum()), "better": BETTER[key]}
                         for i, key in enumerate(KEYS)},
            "counts": counts(rep, tracks), "missing": {"part": c["part"] is None, "drums": c["drums"] is None},
            "bars": f"{info['bars known']} of {info['bar segs']} cues on a known beat grid", "notes": notes, "info": info}


def _render_files(tag: str, cap=None, quick: bool = False, code=None) -> dict:
    """{(recording, mission, seed): path} of a net's renders of one kind (full / capped / quick) by one code (home())."""
    d, out = home(tag, code), {}
    pat = re.compile(r"^(.+)_m(\d+)_s(\d+)" + re.escape(_suffix(cap, quick)) + r"\.json$")
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        m = pat.match(f)
        if m:
            out[(m.group(1), int(m.group(2)), int(m.group(3)))] = os.path.join(d, f)
    return out


def _stack(tag: str, cap=None, quick: bool = False, tracks=None, code=None, label=None) -> dict:
    """A net's renders as blocks: X [measures, blocks, seeds, 2], the mission of every block, and what was counted.
    label = only this held-out set (and the marked missions there are), all of it; None = every render in the folder."""
    from . import goal_check as GC, mark_check as MC
    files = _render_files(tag, cap, quick, code)
    want = []
    if label is not None:
        ms_, sd_ = parse_set(label)
        want = [(s, k_, sd) for s, k_ in ms_ for sd in sd_]
        files = {q: p for q, p in files.items() if q in want or (q[:2] not in HELD12 and q[2] in sd_)}
    if not files:
        raise RuntimeError(f"scoreboard: no renders in {home(tag, code)} (run `scoreboard render` first)")
    reps, bad = {}, []
    for key, p in sorted(files.items()):
        r = json.load(open(p, encoding="utf-8"))
        if r.get("epoch") != RENDER_EPOCH:
            raise RuntimeError(f"scoreboard: {os.path.basename(p)} was rendered at epoch {r.get('epoch')}, the code is at "
                               f"{RENDER_EPOCH}: re-render (scoreboard render <model> --redo)")
        if r.get("invalid"):
            bad.append(os.path.basename(p))
        reps[key] = r
    seeds = sorted({sd for _, _, sd in reps})
    order = {m: i for i, m in enumerate(HELD12)}
    missions = sorted({(s, k_) for s, k_, _ in reps} | {q[:2] for q in want}, key=lambda m: (0, order[m]) if m in order else (1,) + m)
    lack = [f"{s}_m{k_} seed {sd}" for s, k_ in missions for sd in seeds if (s, k_, sd) not in reps]
    if lack or bad:
        raise RuntimeError("scoreboard: incomplete - " + "; ".join(([f"missing: {', '.join(lack)}"] if lack else [])
                           + ([f"the net handed the music back (3 errors) in: {', '.join(bad)}"] if bad else [])))
    tracks = GC._tracks() if tracks is None else tracks
    xs, strata, names, kinds, clean, mins = [], [], [], [], [], 0.0
    cnt, infos, codes, stay = {}, {}, set(), {}
    for mi, (stem, k_) in enumerate(missions):
        rec_file = stem + ".jsonl"
        first = reps[(stem, k_, seeds[0])]
        kind = first.get("set") or ("held" if (stem, k_) in HELD12 else "marked")
        start = _info(rec_file)["spans"][k_][0]
        mom = canon_moments(rec_file, k_)                 # the render starts at the mission's start (t0 = 0)
        ms = _marks_of(rec_file, k_) if kind == "marked" else []
        per = []
        for sd in seeds:
            r = reps[(stem, k_, sd)]
            codes.add(r.get("code"))
            c = GC.columns(r)
            meas, info = _measure(r, mom, MC.rows_of(ms, start, c["t"], c["foe"]) if ms else None, tracks)
            per.append(np.stack([np.stack(meas[key], -1) for key in KEYS]))             # [K, blocks, 2]
            infos[f"{stem}_m{k_}_s{sd}"] = info
            if kind == "held":
                for a, b in counts(r, tracks).items():
                    cnt[a] = cnt.get(a, 0) + b
                stay[f"{stem}_m{k_}_s{sd}"] = stays(r)
        if len({p.shape[1] for p in per}) != 1:
            raise RuntimeError(f"scoreboard: the seeds of {stem} m{k_} do not cover the same minutes: re-render")
        x = np.stack(per, 2)                              # [K, blocks, seeds, 2]
        zero = [i for i, key in enumerate(KEYS) if (key in MARK_KEYS) != (kind == "marked")]
        x[zero] = 0.0                                     # held-out missions feed everything but the marks; marked ones only the marks
        xs.append(x)
        strata += [mi] * x.shape[1]
        names.append(f"{stem}_m{k_}")
        kinds.append(kind)
        clean.append(bool(kind == "marked" and marks_clean(rec_file, first.get("mark_split"))))
        if kind == "held":
            mins += float(first.get("minutes") or 0.0)
    r0 = next(iter(reps.values()))
    return {"X": np.concatenate(xs, 1), "strata": np.asarray(strata, np.int64), "names": names, "kinds": kinds, "clean": clean,
            "seeds": seeds, "counts": cnt, "info": infos, "stays": stays_of(stay), "minutes": mins, "codes": sorted(str(x) for x in codes),
            "model": r0.get("model"), "model_md5": r0.get("model_md5"), "mark_split": int(r0.get("mark_split") or 0),
            "missing": {"part": not all(i["part logged"] for i in infos.values()), "drums": not all(i["drums logged"] for i in infos.values())},
            "bars": f"{sum(i['bars known'] for i in infos.values())} of {sum(i['bar segs'] for i in infos.values())} cues on a known beat grid"}


def _pooled(S: dict, clean=None) -> np.ndarray:
    """X with the marks of missions that are not clean taken out of the pooled number (their own values stay stored)."""
    X = S["X"].copy()
    clean = S["clean"] if clean is None else clean
    i = KEYS.index("marks")
    for mi, (kind, ok) in enumerate(zip(S["kinds"], clean)):
        if kind == "marked" and not ok:
            X[i][S["strata"] == mi] = 0.0
    return X


def _scored(tag: str, cap=None, quick: bool = False) -> tuple:
    """(code, set) of the renders `score <tag>` means when it is not told: the first folder (homes()) with renders of this
    kind; the default set, else 3x3, when all of it is there, else every render in it (None)."""
    for c in homes(tag):
        files = _render_files(tag, cap, quick, c)
        if files:
            for lb in () if quick or cap is not None else (DEFAULT_SET, "3x3"):
                ms_, sd_ = parse_set(lb)
                if all((s, k_, sd) in files for s, k_ in ms_ for sd in sd_):
                    return c, lb
            return c, None
    return None, None


def recount(tag: str, device: str = "cpu", tracks=None, B: int = BOOT) -> list:
    """The boards of this net that were counted by an older rule (their files have another name: SFX) counted again from their
    renders, which hold all the rules need; nothing is played. -> [(code, set)] made; one that cannot be is said and left."""
    made = []
    for c in homes(tag):
        d = home(tag, c)
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            m = re.fullmatch(r"blocks_g\w+?(?:_(\d+x\d+))?\.npz", f)
            lb = m and (m.group(1) or "3x3")
            if m and not f.startswith(f"blocks{SFX}") and not os.path.exists(os.path.join(d, f"blocks{SFX}{_set_sfx(lb)}.npz")):
                try:
                    score(tag, device=device, tracks=tracks, B=B, at=(c, lb))
                    made.append((c, lb))
                except (RuntimeError, OSError, KeyError, ValueError) as e:
                    print(f"scoreboard: the {lb} board of {tag} cannot be counted by today's rules ({e})", file=sys.stderr, flush=True)
    return made


def score(tag: str, cap=None, quick: bool = False, device: str = "cpu", tracks=None, B: int = BOOT, label=None, at=None) -> dict:
    """A net's board from its renders: every measure with its 95 % interval, per mission and per seed. Writes
    <root>/<tag>/board.json and blocks.npz (what compare() resamples). Stops when a mission lacks a seed ("incomplete"),
    when the net handed the music back in a render, or when a render is of another RENDER_EPOCH."""
    code, lb = at or _scored(tag, cap, quick)             # (at = this folder's code and set, no other)
    if label is not None:                                 # (a set was asked for: all of it, by today's code where it was played)
        ms_, sd_ = parse_set(label)
        code, lb = next(((c, label) for c in homes(tag) if all((s, k_, sd) in _render_files(tag, cap, quick, c)
                                                                for s, k_ in ms_ for sd in sd_)), (code, label))
    S = _stack(tag, cap, quick, tracks, code, lb)
    X, strata = _pooled(S), S["strata"]
    val, lo, hi = boot(X, strata, B, 0, device, _vseed(tag), _whole(S))
    held = [n for n, kd in zip(S["names"], S["kinds"]) if kd == "held"]
    mk = [n for n, kd in zip(S["names"], S["kinds"]) if kd == "marked"]
    notes = []
    full = held in ([f"{s}_m{k_}" for s, k_ in q] for q in (HELD, HELD12))
    if not quick and cap is None and held and not full:
        notes.append("not all three held-out missions are in this board (or not all twelve)")
    if not held:
        notes.append("no held-out mission in this board: only the marks are measured")
    if len(S["codes"]) > 1:
        notes.append("the renders were made with different versions of the director's files (same epoch)")
    if mk and not all(S["clean"]):
        notes.append("marks are pooled only over the missions whose last marks this net never trained on: "
                     + (", ".join(n for n, ok in zip(S["names"], S["clean"]) if ok) or "none"))
    if quick:
        notes.append("a quick board: one mission, one seed, 2 minutes - a smoke test, never compared")
    # how much of each held-out mission lies within MOMENT_BACK_S after a major / medium moment: there every move counts
    # as justified, so fidget and whole see little (recordings that log kills have ~10 such moments a minute)
    ck = "time within 10 s after a listed moment"
    cover = {n: round(float(np.mean([S["info"][f"{n}_s{sd}"][ck] or 0.0 for sd in S["seeds"]])), 3) for n in held}
    busy = [f"{n} ({100 * v:.0f} %)" for n, v in cover.items() if v >= 0.6]
    if busy:
        notes.append("most of the time is within 10 s after a major / medium moment on " + ", ".join(busy)
                     + ": nearly every move counts as justified there, so fidget and whole say little on it (see by_mission)")
    measures_ = {}
    for i, key in enumerate(KEYS):
        measures_[key] = {"value": _f(val[i]), "lo": _f(lo[i]), "hi": _f(hi[i]), "n": float(X[i, :, :, 1].sum()), "better": BETTER[key],
                          "by_mission": {n: _f(_ratio(S["X"][i][strata == mi])) for mi, n in enumerate(S["names"])
                                         if (key in MARK_KEYS) == (S["kinds"][mi] == "marked")},
                          "by_seed": {str(sd): _f(_ratio(X[i][:, si])) for si, sd in enumerate(S["seeds"])}}
    board = {"v": VERSION, "model": S["model"], "model_md5": S["model_md5"], "tag": tag, "code": S["codes"][0] if len(S["codes"]) == 1 else "mixed",
             "epoch": RENDER_EPOCH, "g4 rule": G4_RULE, "g2 rule": G2_RULE, "quick": bool(quick), "cap": cap, "complete": bool(not quick and cap is None and full),
             "render code": code, "set": lb, "intervals over": "whole missions" if _whole(S) else "minutes and seeds", "stays": S["stays"],
             "missions": held, "marked": mk, "marks pooled over": [n for n, ok in zip(S["names"], S["clean"]) if ok],
             "mark_split": S["mark_split"], "seeds": S["seeds"], "minutes": round(S["minutes"], 1), "block_s": BLOCK_S, "boot": B,
             "measures": measures_, "counts": S["counts"], "missing": S["missing"], "bars": S["bars"], "notes": notes,
             "time within 10 s after a listed moment": cover,
             "constants": {"crowd": [CROWD_N, CROWD_S], "lull": [LULL_N, LULL_S], "silent": SILENT, "down": DOWN, "full": FULL,
                           "moment back s": MOMENT_BACK_S, "run into s": RUN_INTO_S, "due": DUE},
             "renders": S["info"]}
    path = board_file(tag, cap, quick, code, lb)
    _dump(board, path)
    np.savez(os.path.join(os.path.dirname(path), "blocks" + (_suffix(cap, quick) or SFX + _set_sfx(lb)) + ".npz"), X=S["X"], strata=strata,
             names=np.array(S["names"]), kinds=np.array(S["kinds"]), clean=np.array(S["clean"], bool), seeds=np.array(S["seeds"], np.int64),
             keys=np.array(KEYS), epoch=RENDER_EPOCH, quick=bool(quick))
    board["path"] = path
    return board


def _boards(tag: str, label=None) -> list:
    """[(code or None, set, blocks file)] of a net's full boards, today's code first, then the newest (homes)."""
    out = []
    for c in homes(tag):
        d = home(tag, c)
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            m = re.fullmatch(re.escape(f"blocks{SFX}") + r"(?:_(\d+x\d+))?\.npz", f)
            if m and label in (None, m.group(1) or "3x3"):
                out.append((c, m.group(1) or "3x3", os.path.join(d, f)))
    return out


def _pick(tags, label=None) -> list:
    """[(code, set, blocks file)], one board a net, to compare them on: the same known code and set for all (today's code
    first, then the set with the most renders); else the same known code, each net's largest set; else each net's first."""
    have = [_boards(tg, label) for tg in tags]
    size = lambda x: len(parse_set(x[1])[0]) * len(parse_set(x[1])[1])
    if all(have):
        first = {x[0]: -i for i, x in reversed(list(enumerate(have[0])))}                      # (their order is newest first)
        same = [x for x in have[0] if x[0] and all(any(y[:2] == x[:2] for y in h) for h in have[1:])]
        if same:
            x = max(same, key=lambda x: (first[x[0]], size(x)))
            return [next(y for y in h if y[:2] == x[:2]) for h in have]
        codes = [x[0] for x in have[0] if x[0] and all(any(y[0] == x[0] for y in h) for h in have[1:])]
        if codes:
            return [max((y for y in h if y[0] == codes[0]), key=size) for h in have]
    return [max((y for y in h if y[0] == h[0][0]), key=size) if h else (None, label or "3x3", None) for h in have]


def _blocks(tag: str, at=None) -> dict:
    """What compare() reads of a net; at = one of _boards()."""
    code, label, p = at or _pick([tag])[0]
    if p is None:
        raise RuntimeError(f"scoreboard: no full board for {tag} (run `scoreboard score` on it first; quick and capped boards are not compared)")
    z = np.load(p, allow_pickle=False)
    S = {"X": z["X"], "strata": z["strata"], "names": [str(x) for x in z["names"]], "kinds": [str(x) for x in z["kinds"]],
         "clean": [bool(x) for x in z["clean"]], "seeds": [int(x) for x in z["seeds"]], "keys": tuple(str(x) for x in z["keys"]),
         "epoch": int(z["epoch"]), "quick": bool(z["quick"]), "code": code, "set": label}
    if S["quick"]:
        raise RuntimeError(f"scoreboard: {tag} is a quick board: never compared")
    if S["epoch"] != RENDER_EPOCH or S["keys"] != KEYS:
        raise RuntimeError(f"scoreboard: the board of {tag} is from another version of the scoreboard: score it again (re-render if it says so)")
    return S


def _verdict(row: dict, a_better: bool, b_better: bool) -> str:
    return "b better" if b_better else "a better" if a_better else "no clear difference"


def _cut(S: dict, names: list, seeds: list) -> dict:
    """The blocks of these missions and seeds only."""
    at = [S["names"].index(n) for n in names]
    pick = [np.flatnonzero(S["strata"] == i) for i in at]
    return dict(S, X=S["X"][:, np.concatenate(pick)][:, :, [S["seeds"].index(x) for x in seeds]], names=list(names), seeds=list(seeds),
                strata=np.repeat(np.arange(len(at)), [len(p) for p in pick]), kinds=[S["kinds"][i] for i in at], clean=[S["clean"][i] for i in at])


def shared(*Ss) -> list:
    """The same boards, each cut down to the missions and seeds all of them have (a 3x3 and a 12x1 board share three
    missions x one seed). Stops when that is nothing, or when a mission was not played for the same minutes."""
    names = [n for i, n in enumerate(Ss[0]["names"]) if all(n in S["names"] and S["kinds"][S["names"].index(n)] == Ss[0]["kinds"][i] for S in Ss)]
    seeds = [x for x in Ss[0]["seeds"] if all(x in S["seeds"] for S in Ss)]
    if not names or not seeds:
        raise RuntimeError("scoreboard: these boards have no missions and seeds in common")
    out = [_cut(S, names, seeds) for S in Ss]
    if any(not np.array_equal(S["strata"], out[0]["strata"]) for S in out):
        raise RuntimeError("scoreboard: these boards do not cover the same minutes of the same missions")
    return out


def pair_rows(a: str, b: str, Sa: dict, Sb: dict, device: str = "cpu", B: int = BOOT) -> list:
    """compare()'s rows for one pair (a = the old net, b = the new one), one per measure, on what both have (shared())."""
    Sa, Sb = shared(Sa, Sb)
    both = [x and y for x, y in zip(Sa["clean"], Sb["clean"])]      # marks: only missions clean for both nets
    Xa, Xb = _pooled(Sa, both), _pooled(Sb, both)
    r = boot2(Xa, Xb, Sa["strata"], B, 0, device, [_vseed(a), _vseed(b)], _whole(Sa))
    kind = np.array(Sa["kinds"])[Sa["strata"]]
    test = {}                                             # (held-out missions feed every measure but the marks, marked ones only those)
    for kd in ("held", "marked"):
        ks = [i for i, key in enumerate(KEYS) if (key in MARK_KEYS) == (kd == "marked")]
        if (kind == kd).any():
            q = perm_test(Xa[ks][:, kind == kd], Xb[ks][:, kind == kd], Sa["strata"][kind == kd])
            test.update({KEYS[i]: (float(p), q["unit"], q["floor"]) for i, p in zip(ks, q["p"])})
    rows = []
    for i, key in enumerate(KEYS):
        av, al, ah = (_f(x[i]) for x in r["a"])
        bv, bl, bh = (_f(x[i]) for x in r["b"])
        dv, dl, dh = (_f(x[i]) for x in r["diff"])
        up = BETTER[key] == "higher"
        have = None not in (av, al, ah, bv, bl, bh)
        sep = bool(have and (ah < bl or bh < al))
        sep_dir = None if not sep else ("b better" if (bl > ah) == up else "a better")
        paired = "no data" if None in (dv, dl, dh) else \
            ("b better" if (dl > 0) == up else "a better") if (dl > 0 or dh < 0) else "no clear difference"
        p, unit, floor = test.get(key, (float("nan"), None, None))
        clear = None if dv is None or not p < CLEAR_P else "b better" if (dv > 0) == up else "a better"
        rows.append({"a": a, "b": b, "measure": key, "better": BETTER[key], "a_val": av, "a_ci": [al, ah], "b_val": bv, "b_ci": [bl, bh],
                     "diff": dv, "diff_ci": [dl, dh], "separate": sep, "separate_dir": sep_dir, "paired": paired,
                     "p": _f(p), "clear": clear, "swapped": unit, "smallest p": floor})
    return rows


def promotion(rows: list) -> dict:
    """The scoreboard's part of the promotion rule for one pair (a = the live net, b = the candidate): clearly better
    (perm_test, "clear") on fit or on once; silence outside a lull within its goal line (the whole interval) or better with
    intervals apart; clearly worse, by the same test, on none of GUARDED, where silence within its line is never worse.
    The gate guard (nn/gate_compare.guard) and the user's ear are not in here."""
    by = {r["measure"]: r for r in rows}
    better = [m for m in PROMOTE_ON if by[m]["clear"] == "b better"]
    met = [m for m, line in SILENCE_LINE.items() if by[m]["b_ci"][1] is not None and by[m]["b_ci"][1] <= line]
    worse = [m for m in GUARDED if by[m]["clear"] == "a better" and m not in met]
    quiet = "silence_bad" in met or by["silence_bad"]["separate_dir"] == "b better"
    return {"a": rows[0]["a"], "b": rows[0]["b"], "better on": better, "clearly worse on": worse, "silence ok": quiet,
            "paired test says worse on": [m for m in GUARDED if by[m]["paired"] == "a better"],
            "passes": bool(better and quiet and not worse)}


def compare_path(a: str, b: str, label=None, code=None) -> str:
    return os.path.join(root(), f"compare_{a}_vs_{b}{SFX}{_set_sfx(label)}{'_c' + code if code else ''}.json")


def _about(Sa: dict, Sb: dict) -> dict:
    """What a pair was compared on, and what to be careful about."""
    A, _ = shared(Sa, Sb)
    held = [n for n, kd in zip(A["names"], A["kinds"]) if kd == "held"]
    same, warn = bool(Sa["code"]) and Sa["code"] == Sb["code"], []
    if not same:
        nm = lambda S: S["code"] or "not known (from before 2026-12-22)"
        warn.append(f"DIFFERENT CODE: the old net was played by code {nm(Sa)}, the new one by {nm(Sb)}. A difference can come from "
                    f"the code instead of the net; `scoreboard run` on the older one plays it again")
    out = {"missions": held, "marked": [n for n, kd in zip(A["names"], A["kinds"]) if kd != "held"], "seeds": A["seeds"],
           "renders a net": len(held) * len(A["seeds"]), "sets": [Sa["set"], Sb["set"]], "codes": [Sa["code"], Sb["code"]], "same code": same}
    left = [len(S["names"]) * len(S["seeds"]) - len(A["names"]) * len(A["seeds"]) for S in (Sa, Sb)]
    if any(left):
        warn.append(f"only what both nets have is compared: {left[0]} renders of the old and {left[1]} of the new net are left out")
    return dict(out, warnings=warn)


def compare(tags, device: str = "cpu", B: int = BOOT, label=None) -> dict:
    """Two or more nets, measure by measure. Every pair (earlier = a, later = b) on the missions and seeds both have, by the
    same code where there is such a pair of boards (_pick; label = only boards of this set): the paired test, and as
    before whether the two 95 % intervals separate and whether the interval of the difference excludes 0. Writes one
    compare_<a>_vs_<b>*.json per pair."""
    tags = [_tag(x) for x in tags]
    if len(tags) < 2 or len(set(tags)) != len(tags):
        raise RuntimeError("scoreboard: compare wants two or more different nets")
    for tg in tags:
        recount(tg, device, B=B)
    S = {tg: _blocks(tg, at) for tg, at in zip(tags, _pick(tags, label))}
    out = {"v": VERSION, "epoch": RENDER_EPOCH, "nets": tags, "table": {}, "pairs": [], "promotion": [], "on": []}
    for tg, T in zip(tags, shared(*S.values())):
        val, lo, hi = boot(_pooled(T), T["strata"], B, 0, device, _vseed(tg), _whole(T))
        out["table"][tg] = {key: {"value": _f(val[i]), "lo": _f(lo[i]), "hi": _f(hi[i])} for i, key in enumerate(KEYS)}
    for i in range(len(tags)):
        for j in range(i + 1, len(tags)):
            a, b = tags[i], tags[j]
            rows = pair_rows(a, b, S[a], S[b], device, B)
            pr, on = promotion(rows), _about(S[a], S[b])
            out["on"].append(dict(on, a=a, b=b))
            out["pairs"] += rows
            out["promotion"].append(pr)
            _dump({"v": VERSION, "epoch": RENDER_EPOCH, "rule": COMPARE_RULE, "a": a, "b": b, "on": on, "pairs": rows, "promotion": pr,
                   "marks pooled over": [n for n, x, y in zip(*(lambda A, C: (A["names"], A["clean"], C["clean"]))(*shared(S[a], S[b]))) if x and y]},
                  compare_path(a, b, S[a]["set"] if S[a]["set"] == S[b]["set"] else "mixed", S[a]["code"] if on["same code"] else None))
    return out


def _p(p) -> str:
    return "no data" if p is None else f"{p:.2g}"


def show_compare(out: dict) -> str:
    """One table, measures down, nets across; then what each pair was compared on, and one line per
    pair and measure that differs."""
    from .goal_check import TEXT, _pc
    TEXT = {**{k_: ("share", k_) for k_ in BETTER}, **TEXT}      # (a measure without a sentence of its own: 2026-12-26 it broke the table)
    def cell(key, m):
        if m["value"] is None:
            return "no data"
        f = _pc if TEXT[key][0] == "share" else (lambda x: f"{x:.2f}") if TEXT[key][0] == "rate" else (lambda x: f"{100 * x:+.0f}")
        return f"{f(m['value'])} [{f(m['lo'])}, {f(m['hi'])}]"
    nets = out["nets"]
    w = max(22, max(len(n) for n in nets) + 2)
    lines = ["measure".ljust(16) + "".join(n.ljust(w) for n in nets)]
    for key in KEYS:
        lines.append(f"{key} ({'+' if BETTER[key] == 'higher' else '-'})".ljust(16) + "".join(cell(key, out["table"][n][key]).ljust(w) for n in nets))
    lines.append("(+ higher is better, - lower is better; shares in %, fidget in moves a minute, marks in points above chance)")
    for q in out["on"]:
        lines.append(f"{q['a']} vs {q['b']}: compared on {len(q['missions'])} missions x {len(q['seeds'])} seed{'s' * (len(q['seeds']) != 1)} "
                     f"both have ({q['renders a net']} renders a net)")
        lines += [f"  !! {x}" for x in q["warnings"]]
    for lo_ in sorted({(r["a"], r["b"], r["smallest p"]) for r in out["pairs"] if r["measure"] == "fit" and (r["smallest p"] or 0) >= CLEAR_P}):
        lines.append(f"  !! too few renders for the paired test: p cannot get below {lo_[2]:.2g} ({lo_[0]} vs {lo_[1]}), so nothing can be clearly better or worse")
    for r in out["pairs"]:
        if r["clear"] or r["separate"] or r["paired"] in ("a better", "b better"):
            who = r["b"] if (r["clear"] or r["separate_dir"] or r["paired"]) == "b better" else r["a"]
            lines.append(f"{r['measure']}: {who} better than {r['a'] if who == r['b'] else r['b']} - "
                         + (f"clearly (paired test p = {r['p']:.2g}, needs < {CLEAR_P:g})" if r["clear"] else
                            f"not clearly (paired test p = {_p(r['p'])}, needs < {CLEAR_P:g})")
                         + ("; the intervals separate" if r["separate"] else ""))
    for p in out["promotion"]:
        lines.append(f"promotion {p['a']} -> {p['b']}: " + ("the measures allow it" if p["passes"] else "no")
                     + f" (better on {p['better on'] or 'nothing'}; clearly worse on {p['clearly worse on'] or 'nothing'}; "
                     + ("silence within its goal line)" if p.get("silence ok") else "silence over its goal line)")
                     + "; then the gate guard and the user's ear")
    return "\n".join(lines)


# ── command line ───────────────────────────────────────────────────────────────────────────────────────────
def _device(cpu: bool) -> str:
    if cpu:
        return "cpu"
    if game_running():
        raise GameStarted("Darktide is running (the intervals are a GPU job; --cpu runs them without the card)")
    return "cuda"


def _job(name: str, device: str):
    import contextlib
    if device != "cuda":
        return contextlib.nullcontext()
    from .gpu import job
    return job(name, need_mb=300)


def main(a: list) -> int:
    clean_env()
    opt = {"--seeds": None, "--only": None, "--minutes": None, "--part": None, "--set": None}
    flags, rest, i = set(), [], 0
    while i < len(a):
        if a[i] in opt:
            opt[a[i]] = a[i + 1]
            i += 2
        elif a[i] in ("--redo", "--quick", "--cpu"):
            flags.add(a[i])
            i += 1
        else:
            rest.append(a[i])
            i += 1
    if not rest or rest[0] not in ("missions", "render", "score", "compare", "run") or (rest[0] != "missions" and len(rest) < 2):
        print(__doc__)
        return 1
    cmd, quick = rest[0], "--quick" in flags
    cap = None if quick or opt["--minutes"] is None else float(opt["--minutes"])
    if opt["--only"] not in (None, "held", "marked"):
        raise RuntimeError("scoreboard: --only held | marked")
    label = opt["--set"]
    parse_set(label or DEFAULT_SET)                       # (a set that does not exist stops here)
    try:
        if cmd == "missions":
            held = held_out(HELD12)
            el = eligible()
            print(json.dumps({"default set": DEFAULT_SET, "code": code_hash(),
                              "held out (12x..)": [[f, k, round((b - x) / 60, 1)] for f, k, x, b in held],
                              "of them in 3x..": [[f"{s}.jsonl", k] for s, k in HELD],
                              "spares": [[f, k, round((b - x) / 60, 1)] for f, k, x, b in el if (f[:-6], k) not in HELD12],
                              "marked": [[f, k, round((b - x) / 60, 1), "clean for older nets" if marks_clean(f, 0) else
                                          "older nets trained on all of it"] for f, k, x, b in marked()]}, indent=1))
            return 0
        if cmd in ("render", "run"):
            seeds = None if opt["--seeds"] is None else tuple(int(x) for x in opt["--seeds"].split(","))
            part = tuple(int(x) for x in opt["--part"].split("/")) if opt["--part"] else None      # "0/3"
            if part and (cmd != "render" or not 0 <= part[0] < part[1]):
                raise RuntimeError("scoreboard: --part i/n goes with render, i from 0")
            rep = render(rest[1], seeds, opt["--only"], cap, "--redo" in flags, quick, part, label)
            print(json.dumps(rep, indent=1), flush=True)
            if cmd == "render":
                return 0
            tag = rep["tag"]
            label = None if seeds or opt["--only"] == "marked" or quick or cap is not None else label or DEFAULT_SET
        else:
            tag = _tag(rest[1])
        if cmd in ("score", "run"):
            from . import goal_check as GC
            dev = _device("--cpu" in flags)
            with _job("scoreboard score " + tag, dev):
                board = score(tag, cap, quick, dev, label=label)
            print(GC.show(ticks(board)))
            print(board["path"])
            return 0
        dev = _device("--cpu" in flags)
        with _job("scoreboard compare", dev):
            out = compare(rest[1:], dev, label=label)
        print(show_compare(out))
        return 0
    except GameStarted as e:
        print(f"not run: game running ({e})", flush=True)
        return EXIT_GAME


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        code = main(sys.argv[1:])
    except RuntimeError as e:
        print(str(e), file=sys.stderr, flush=True)
        code = 1
    sys.exit(code)
