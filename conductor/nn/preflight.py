"""Switch check before a training run and before a net is installed (training fix 2026-12-19, plan B5).

Pass 20 lost its marks to a typo in one switch, and CONDUCTOR_REST_LONG was "training only" in a comment while three
nets carried it into the game. One place now says which switches the GAME reads (LIVE_FLAGS: they belong in a net's
switch file, models/<net>.env.json, which app.py / rollout.py / the scoreboard set before the net is loaded) and checks:

  check(sidecar, env)        the training switches against the switch file the run writes: every live switch the same
                             on both sides, nothing in the file the game does not read, no switch without the one it
                             needs, no switch name the code does not know (a typo trains without the feature)
  check_ckpt(model, sidecar) a trained net against its switch file: the input groups it was trained with (mission end,
                             its own state, airlocks, "move now", ...) are the ones the file turns on
  write(path, env)           the switch file of a run, from its environment

    python -m conductor.nn.preflight check [--sidecar models/<net>.env.json] [--model models/<net>.pt] [--allow NAME ...]
    python -m conductor.nn.preflight write models/<net>.env.json
Both read the environment they are run in. Exit code 5 and one line per problem when anything is wrong; 0 and "ok" else.
Nothing here loads the net's code (it only reads names from the source files), so it can run first in a chain script.
"""
from __future__ import annotations

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = "CONDUCTOR_"
# what the game reads: the move list, the player and the net's inputs. All of these, and only these, go in a switch file.
SIDECAR_BASE = tuple(P + n for n in (
    "DJ_STEMS", "EVENTS", "EV", "TIERS", "FREE", "RISERS", "EARLY_CHANGE", "SEAMLESS", "STEM_ROOM", "BOSS", "FIT", "FIGHT", "BIG",
    "REST_MOVES", "REST_LONG", "MISSION_END", "KILL_MOMENTS", "CRASH_HITS", "FORESEE"))
LIVE_FLAGS = SIDECAR_BASE + tuple(P + n for n in (
    "BLEND_LEAD", "CUT_BLEND",                                   # the blend lead time; the "land now" move
    "STATE_IN", "MUSIC_BACK", "JUMP_BLEND",                      # 2026-12-19: nn/state_in.py
    "REST_NOCLIP",                                               # 2026-12-19: net_director, the rest's end point
    "AIRLOCK",                                                   # 2026-12-19: nn/airlock.py, the net's airlock inputs
    "MOVE_NOW",                                                  # 2026-12-19: the game follows the net's own "move now" output
    "INSERT_OVER_BLEND",                                         # 2026-12-20: reflex.play_net / net_director._free: an insert over a blend
    "AHEAD_MOVES",                                               # 2026-12-20 pass 24: nn/ahead.py, two more moves in the list
    "HUB_TRAIN",                                                 # 2026-12-20 pass 24: the net's "in the hub" inputs (feedback.table)
    "SHORT_LOOPS",                                               # 2026-12-21 pass 25: nn/loops.py, the loop moves, 1-2 bar joins, two inputs
    "WAY_OUT",                                                   # 2026-12-21: conductor_net.way_out, a hop out of a running blend
    "HEARD",                                                     # 2026-12-21: nn/heard.py, blends judged by what is heard on the way, four inputs
    "HUB_MOVES",                                                 # 2026-12-21 pass 25: the hub's list: calm songs, calm landings
    "HORDE_COUNT",                                               # 2026-12-21: reflex.py, hordes from the enemy counts; swings are no moment
    "KILL_STANDOUT",                                             # 2026-12-21: reflex.py, only a special that stands out is a moment
    "STUCK_DUE",                                                 # 2026-12-22: nn/loops.py, an intense stretch gone round twice = due
    "LEAD_TIMES",                                                # 2026-12-22: tiers.moves names the bar the player really lands on
    "FILL_JOIN",                                                 # 2026-12-23: nn/ahead.py, one bar of drums between intense parts
    "SONG_INTRO",                                                # 2026-12-23: nn/gpu_routes.py, 4 bars or more into another song
    "REAL_FIGHT", "NET_EAR",                                     # 2026-12-25: nn/fight.py (three inputs), nn/net_ear.py (it hears its joins)
    "CLASH",                                                     # 2026-12-26: nn/clash.py, the "last blow" input is who is together
    "MORE_BLENDS",                                               # 2026-12-25: nn/more_blends.py, more ways to join, one input
    "BLEND_CTL"))                                                # 2026-12-24: routes.py, levels and low / high knobs in the blends
# 2026-12-20 pass 24: its switches come as a set. Any one on -> all must be on, the oversampling > 1, the hub kept in training.
# (`check --need-pass24` asks for them whether or not one is set: the chain script uses it.)
PASS24 = tuple(P + n for n in ("FB_AHEAD", "AHEAD_MOVES", "FB_CROWD_NOJUMP", "HUB_TRAIN"))
PASS24_NUM = P + "AHEAD_WEIGHT"
PASS24_TEACHER_MAX = P + "AHEAD_TEACHER_MAX"
# 2026-12-21 pass 25: its switches come as a set, on top of pass 24's (`check --need-pass25`)
PASS25 = tuple(P + n for n in ("SHORT_LOOPS", "HUB_MOVES", "FB_LOOP", "HEARD", "WAY_OUT", "HORDE_COUNT"))
HITS = tuple(P + n for n in ("KILL_STANDOUT", "FB_HITS"))         # 2026-12-21: fewer hits, a set with HIT_WEIGHT (`check --need-hits`)
HIT_WEIGHT = P + "HIT_WEIGHT"
PASS25_TEACHER_MAX = P + "FB_LOOP_TEACHER_MAX"
PASS25_HUB_STARTS = P + "HUB_STARTS"                             # the share of hub decisions with a calm song put at any position
# a live switch whose value follows from a training switch: the file's value must be the training one's
DERIVED = {P + "MOVE_NOW": P + "TGT_GO"}
NUMBERS = (P + "EARLY_CHANGE", P + "BLEND_LEAD")                 # live switches that are a number of seconds, not 0 / 1
# renders, tests and the chain's own bookkeeping: never in a switch file (names, or the start of a family of names)
TOOL_FLAGS = (P + "DIRECTOR_SEED", P + "NET_RECENT", P + "BACK_TEST", P + "CHECKS_1219", P + "SCOREBOARD_DIR", P + "ROUND")
TEST_ONLY = (P + "BACK_TEST", P + "TIER_TEST")                   # must not be set in a training run at all
# switch -> the switches it needs (each a tuple of names that must be "1"); read on the training side and on the file
NEEDS = {
    P + "MUSIC_BACK": (P + "STATE_IN",),                         # the move is offered from the state
    P + "REST_LONG": (P + "REST_MOVES", P + "DJ_STEMS"),         # 16 bars is one of the music-out moves, which are DJ moves
    P + "REST_MOVES": (P + "DJ_STEMS",),
    P + "TGT_GO": (P + "STATE_IN",),                             # "move now" is learned from what it already did
    P + "ROUNDS": (P + "STATE_IN",),                             # self-training rounds train on the net's own state
    P + "INSERT_OVER_BLEND": (P + "STATE_IN", P + "TIERS"),      # it reads the state's running blend, and inserts are tier moves
    P + "TGT_PREFLIGHT": (P + "FB_REST_SPAN",),                  # the teacher check asks for silence scored over its length
    P + "FB_AHEAD": (P + "FREE",),                               # 2026-12-20 pass 24: points on feedback.table
    P + "FB_CROWD_NOJUMP": (P + "FREE",),
    P + "FB_ONE_ANSWER": (P + "FB_LOOP",),                       # 2026-12-22: laid over the points only with pass 24 / 25's on
    P + "FB_HELD2": (P + "FB_ONE_ANSWER", P + "FB_REST_SPAN", P + "TIERS"),   # 2026-12-22: its rule, and when enemies are back
    P + "LEAD_TIMES": (P + "TIERS",),
    P + "STUCK_DUE": (P + "STATE_IN",),
    P + "FILL_JOIN": (P + "SHORT_LOOPS", P + "RISERS"),
    P + "SONG_INTRO": (P + "SEAMLESS",),
    P + "BLEND_CTL": (P + "SEAMLESS", P + "SHORT_LOOPS", P + "JUMP_BLEND"),
    P + "MORE_BLENDS": (P + "BLEND_CTL", P + "HEARD", P + "STATE_IN", P + "FILL_JOIN"),
    P + "REAL_FIGHT": (P + "FREE", P + "TIERS", P + "FB_LOOP", P + "FB_HELD2", P + "MORE_BLENDS"),   # its points need when a move is heard
    P + "CLASH": (P + "REAL_FIGHT",),
    P + "KNOWN": (P + "FREE", P + "FORESEE", P + "REAL_FIGHT", P + "CLASH"),   # 2026-12-27: teachers without hindsight
    P + "NET_EAR": (P + "FREE", P + "JOIN_EAR"),
    P + "FB_FILL": (P + "FB_HELD2", P + "FB_LOOP", P + "FILL_JOIN"),
    P + "FB_INTRO": (P + "FB_AHEAD", P + "SONG_INTRO"),
    P + "END_STAY": (P + "MISSION_END",),
    P + "FB_BEGUN": (P + "FB_LOOP",),
    P + "HUB_TRAIN": (P + "FREE",),
    P + "AHEAD_MOVES": (P + "SEAMLESS",),                        # its "[lead style]" names play as that AI blend only with it
    P + "SHORT_LOOPS": (P + "AHEAD_MOVES", P + "SEAMLESS", P + "FREE"),   # 2026-12-21 pass 25: the loop moves are the ahead slots
    P + "WAY_OUT": (P + "STATE_IN",),
    P + "HEARD": (P + "SHORT_LOOPS",),                           # it decides which blends nn/ahead.py may leave long
    P + "HUB_MOVES": (P + "HUB_TRAIN", P + "SEAMLESS", P + "FREE"),       # training knows the hub through it (m["hub"])
    P + "KILL_STANDOUT": (P + "KILL_MOMENTS",),
    P + "HORDE_COUNT": (P + "TIERS",),
    P + "FB_LOOP": (P + "FB_AHEAD", P + "FB_CROWD_NOJUMP", P + "HUB_TRAIN", P + "SHORT_LOOPS"),   # points on pass 24's flags and the new input
}
# training switches of this fix that are 0 / 1 (a value like "true" would silently be off)
BOOLS = tuple(P + n for n in ("FB_REST_SPAN", "FB_ROUGH_PLACES", "FB_MARK_SILENCE", "GOALS_1219", "MARKS", "MARKS_ROUGH", "TGT_GO",
                              "TGT_PREFLIGHT", "MARK_COMEBACK", "MARK_OVERRIDE_ALL", "SKIP_HUB",
                              "FB_AHEAD", "AHEAD_MOVES", "FB_CROWD_NOJUMP", "HUB_TRAIN", "SHORT_LOOPS", "HEARD", "WAY_OUT", "HUB_MOVES", "FB_LOOP", "KILL_STANDOUT", "FB_HITS", "FB_ONE_ANSWER",
                              "HORDE_COUNT", "FB_HELD2", "LEAD_TIMES", "STUCK_DUE", "KEEP_LAST",
                              "FILL_JOIN", "SONG_INTRO", "FB_FILL", "FB_INTRO", "END_STAY", "FB_BEGUN", "BLEND_CTL", "MORE_BLENDS", "COHERE", "JOIN_EAR", "REAL_FIGHT", "NET_EAR", "CLASH", "KNOWN"))


def _on(d: dict, k: str) -> bool:
    return str(d.get(k, "0")) == "1"


def _norm(v) -> str:
    """A switch value as the code reads it: unset = "0"; numbers by value ("45" = "45.0")."""
    if v is None or str(v).strip() == "":
        return "0"
    try:
        f = float(v)
        return str(int(f)) if f == int(f) else repr(f)
    except (TypeError, ValueError):
        return str(v)


def known_names() -> set:
    """Every CONDUCTOR_ name the code mentions (the package's .py files, read as text)."""
    out = set()
    root = os.path.join(HERE, "conductor")
    for dp, _, fs in os.walk(root):
        if "__pycache__" in dp:
            continue
        for f in fs:
            if f.endswith(".py"):
                try:
                    out.update(re.findall(r"CONDUCTOR_[A-Z0-9_]+", open(os.path.join(dp, f), encoding="utf-8", errors="replace").read()))
                except OSError:
                    pass
    return out


def check(sidecar: dict, env: dict, allow=()) -> list:
    """Problems between a run's switches (env: any mapping, only CONDUCTOR_ names are read) and the switch file it writes
    for its net (sidecar: {name: value}). [] = fine."""
    env = {k: str(v) for k, v in env.items() if k.startswith(P)}
    side = {str(k): str(v) for k, v in (sidecar or {}).items()}
    bad = []
    for k in LIVE_FLAGS:                                         # the game must be told what training did
        src = DERIVED.get(k, k)
        a, b = _norm(env.get(src)), _norm(side.get(k))
        if a != b:
            bad.append(f"{k}: training has {src}={env.get(src, '(unset)')}, the switch file says {side.get(k, '(unset)')}")
    for k in side:                                               # nothing in the file the game does not read
        if k not in LIVE_FLAGS:
            tool = any(k == t or (t.endswith("ROUND") and k.startswith(t)) for t in TOOL_FLAGS)
            bad.append(f"{k} is in the switch file but is {'a tool / test switch' if tool else 'not a switch the game reads'}")
    for where, d in (("training", env), ("the switch file", side)):
        for k, need in NEEDS.items():
            on = _on(d, k) if k != P + "ROUNDS" else _norm(d.get(k)) not in ("0",)
            if on:
                for n in need:
                    if not _on(d, n) and (d is env or n in LIVE_FLAGS):   # (a teachers' switch is never in the game's file)
                        bad.append(f"{where}: {k} is on but {n} is not (it needs it)")
        for k in LIVE_FLAGS:
            if k not in NUMBERS and k in d and d[k] not in ("0", "1"):
                bad.append(f"{where}: {k}={d[k]!r} is neither 0 nor 1 (it would read as off)")
    for k in BOOLS:
        if k in env and env[k] not in ("0", "1"):
            bad.append(f"training: {k}={env[k]!r} is neither 0 nor 1 (it would read as off)")
    for k in TEST_ONLY:
        if _norm(env.get(k)) != "0":
            bad.append(f"training: {k} is a test switch and must not be set in a run")
    if _on(env, P + "CLASH") and not _on(env, P + "KNOWN"):         # 2026-12-27 user: no lesson from what it could not know
        bad.append("training: CONDUCTOR_CLASH without CONDUCTOR_KNOWN (the clash lesson would read the recording's own future)")
    if _on(env, P + "TGT_GO") and _on(env, P + "GOALS_1219") and _on(env, P + "MARK_OVERRIDE_ALL"):
        bad.append("training: CONDUCTOR_TGT_GO with CONDUCTOR_MARK_OVERRIDE_ALL=1 (a mark would replace every other teacher, "
                   "the 'move now' target included)")
    try:
        if float(env.get(P + "STATE_SYNTH", "0") or 0) and not _on(env, P + "STATE_IN"):
            bad.append("training: CONDUCTOR_STATE_SYNTH is set but CONDUCTOR_STATE_IN is not (it would do nothing)")
    except ValueError:
        bad.append(f"training: CONDUCTOR_STATE_SYNTH={env.get(P + 'STATE_SYNTH')!r} is not a number")
    bad += pass24(env, need=False)
    bad += pass25(env, need=False)
    bad += hits(env, need=False)
    names = known_names() | set(LIVE_FLAGS) | set(DERIVED.values()) | set(BOOLS) | set(NEEDS) | set(TEST_ONLY)
    for k in sorted(set(env) | set(side)):                       # a name the code never reads: a typo
        if k not in names and k not in allow:
            bad.append(f"{k}: no such switch in the code (a typo? it would do nothing)")
    return bad


def pass24(env: dict, need: bool = False) -> list:
    """2026-12-20 pass 24: problems with its switches (training side). need: they must be on (the chain asks), else only
    when one of them is set."""
    env = {k: str(v) for k, v in env.items() if k.startswith(P)}
    if not need and not any(_on(env, k) for k in PASS24):
        return []
    bad = [f"pass 24: {k} is not on (it is {env.get(k, 'unset')!r})" for k in PASS24 if not _on(env, k)]
    try:
        if not float(env.get(PASS24_NUM, "1") or 1) > 1.0:
            bad.append(f"pass 24: {PASS24_NUM} must be more than 1 (it is {env.get(PASS24_NUM, 'unset')!r})")
    except ValueError:
        bad.append(f"pass 24: {PASS24_NUM}={env.get(PASS24_NUM)!r} is not a number")
    if _norm(env.get(P + "SKIP_HUB")) != "0":
        bad.append(f"pass 24: CONDUCTOR_HUB_TRAIN trains on the hub, but CONDUCTOR_SKIP_HUB={env.get(P + 'SKIP_HUB')!r} drops it")
    try:
        mx = float(env.get(PASS24_TEACHER_MAX, "0") or 0)
        if need and not 0.0 < mx < 1.0:
            bad.append(f"pass 24: {PASS24_TEACHER_MAX} must be a share between 0 and 1 (it is {env.get(PASS24_TEACHER_MAX, 'unset')!r})")
    except ValueError:
        bad.append(f"pass 24: {PASS24_TEACHER_MAX}={env.get(PASS24_TEACHER_MAX)!r} is not a number")
    return bad


def pass25(env: dict, need: bool = False) -> list:
    """2026-12-21 pass 25: problems with its switches (training side), as pass24()."""
    env = {k: str(v) for k, v in env.items() if k.startswith(P)}
    if not need and not any(_on(env, k) for k in PASS25):
        return []
    bad = [f"pass 25: {k} is not on (it is {env.get(k, 'unset')!r})" for k in PASS25 if not _on(env, k)]
    bad += [f"pass 25 needs pass 24's: {x}" for x in pass24(env, need=True)]
    for k, top in ((PASS25_TEACHER_MAX, 1.0), (PASS25_HUB_STARTS, 0.2)):
        try:
            if not 0.0 < float(env.get(k, "0") or 0) < top:
                bad.append(f"pass 25: {k} must be above 0 and below {top:g} (it is {env.get(k, 'unset')!r})")
        except ValueError:
            bad.append(f"pass 25: {k}={env.get(k)!r} is not a number")
    return bad


def hits(env: dict, need: bool = False) -> list:
    """2026-12-21: problems with the fewer-hits switches (training side), as pass24()."""
    env = {k: str(v) for k, v in env.items() if k.startswith(P)}
    if not need and not any(_on(env, k) for k in HITS):
        return []
    bad = [f"fewer hits: {k} is not on (it is {env.get(k, 'unset')!r})" for k in HITS if not _on(env, k)]
    try:
        if _on(env, P + "FB_HELD2"):                             # 2026-12-22 audit: "answered already" is right now; drawing those
            float(env.get(HIT_WEIGHT, "1") or 1)                 # more often again and again is what the net memorised
        elif not float(env.get(HIT_WEIGHT, "1") or 1) > 1.0:
            bad.append(f"fewer hits: {HIT_WEIGHT} must be more than 1 (it is {env.get(HIT_WEIGHT, 'unset')!r})")
    except ValueError:
        bad.append(f"fewer hits: {HIT_WEIGHT}={env.get(HIT_WEIGHT)!r} is not a number")
    return bad


def guess_problem():
    """None when cache/nn/judge2/guess_check.json was measured on today's marks, else what is wrong and how to refresh it.
    (Training only warns and goes on without any guess: CONDUCTOR_FB_GUESS_CHECK=1 then does nothing.)"""
    from . import guess_check as GC
    how = "refresh it: python -m conductor.nn.guess_check (small nets on the graphics card, ~6 min)"
    p = os.path.join(GC.OUT_DIR, "guess_check.json")
    try:
        d = json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError) as e:
        return f"{p} cannot be read ({type(e).__name__}); {how}"
    if (d.get("signature") or {}) != GC.signature():
        return f"guess_check.json is stale (measured {d.get('when')}, the marks or the marker changed since): the guesses would all be off; {how}"
    return None


def check_ckpt(model: str, sidecar: dict) -> list:
    """Problems between a trained net and its switch file: what the net was trained with is what the file turns on."""
    import torch
    side = {str(k): str(v) for k, v in (sidecar or {}).items()}
    ck = torch.load(model, map_location="cpu", weights_only=False)
    bad = []
    pairs = (("end", "MISSION_END", "the mission-end inputs"), ("nst", "STATE_IN", "its own state as inputs"),
             ("air", "AIRLOCK", "the airlock inputs"), ("go", "MOVE_NOW", "the trained 'move now' output"),
             ("tiers", "TIERS", "its own layers / inserts"), ("free", "FREE", "playing without rules on top"),
             ("fore", "FORESEE", "the forecast inputs"), ("ev", "EV", "the song event map"),
             ("ear", "NET_EAR", "hearing its own joins"))
    for key, flag, what in pairs:
        has, on = bool(ck.get(key)), _on(side, P + flag)
        if has and not on:
            bad.append(f"the net was trained with {what} (checkpoint '{key}' = {ck.get(key)!r}) but its switch file has {P + flag} off")
        elif on and not has:
            bad.append(f"the switch file turns {P + flag} on but the net was trained without {what} (checkpoint '{key}' = {ck.get(key)!r})")
    nst = int(ck.get("nst") or 0)
    if nst:
        from .state_in import COLS
        if nst != len(COLS):
            bad.append(f"the net has {nst} state inputs, this code builds {len(COLS)}")
    air = int(ck.get("air") or 0)
    if air:
        from .airlock import NF
        if air != NF:
            bad.append(f"the net has {air} airlock inputs, this code builds {NF}")
    if "state" not in ck or not hasattr(ck["state"], "keys"):
        bad.append("the checkpoint's 'state' is not the net's weights")
    return bad


def sidecar_of(env: dict) -> dict:
    """The switch file a run with these switches writes: every live switch, as the game must read it."""
    return {k: _norm(env.get(DERIVED.get(k, k))) for k in LIVE_FLAGS}


def write(path: str, env: dict, allow=()) -> dict:
    """Write a net's switch file from a run's switches. Never the installed net's own file (installing a net is
    install_net.sh's job, on the user's order)."""
    if os.path.basename(path).lower() == "conductor_net.env.json":
        raise SystemExit("preflight: not writing the installed net's switch file (conductor_net.env.json)")
    side = sidecar_of(env)
    bad = check(side, env, allow)
    if bad:
        raise SystemExit("preflight: " + "; ".join(bad))
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(side, fh)
    os.replace(path + ".tmp", path)
    return side


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    env = {k: v for k, v in os.environ.items() if k.startswith(P)}
    opt = lambda n: a[a.index(n) + 1] if n in a and a.index(n) + 1 < len(a) else None
    allow = [a[i + 1] for i, x in enumerate(a[:-1]) if x == "--allow"]
    bad = []
    if a[:1] == ["check"]:
        side = sidecar_of(env)
        if opt("--sidecar"):
            try:
                side = json.load(open(opt("--sidecar"), encoding="utf-8"))
            except (OSError, ValueError) as e:
                bad.append(f"switch file {opt('--sidecar')}: {e}")
        bad += check(side, env, allow)
        if "--need-pass24" in a:                                 # 2026-12-20: the pass 24 chain asserts its switches are on
            bad += [b_ for b_ in pass24(env, need=True) if b_ not in bad]
        if "--need-pass25" in a:                                 # 2026-12-21: the pass 25 chain, and its guesses must count
            bad += [b_ for b_ in pass25(env, need=True) if b_ not in bad]
            g_ = guess_problem() if _on(env, P + "FB_GUESS_CHECK") else None
            bad += [g_] if g_ else []
        if "--need-hits" in a:
            bad += [b_ for b_ in hits(env, need=True) if b_ not in bad]
        if opt("--model"):
            try:
                bad += check_ckpt(opt("--model"), side)
            except (OSError, KeyError, RuntimeError) as e:
                bad.append(f"net {opt('--model')}: {e!r}")
    elif a[:1] == ["write"] and len(a) >= 2:
        try:
            write(a[1], env, allow)
        except SystemExit as e:
            bad.append(str(e))
    else:
        print(__doc__)
        return 0
    for b in bad:
        print("PREFLIGHT: " + b, flush=True)
    if bad:
        return 5
    print("preflight ok: " + " ".join(f"{k[len(P):]}={v}" for k, v in sidecar_of(env).items() if v != "0"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
