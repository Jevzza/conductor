"""What the net is thinking, in words, for the watch page (2026-12-12 user: "hey, I think this is what's happening right here
and I'm reacting to it this way").

Nothing here is made up: "see" is the telemetry the net was fed, "react" is what it did, "why" is the rule or the score that
decided it, and "drivers" is measured - its move urge is run again with one input set to quiet, and the difference is how much
that input matters now. "unseen" is what the game says and the net has no input for (nets, pounces, being down).
Only runs while the watch page traces (CONDUCTOR_TRACE), and in standalone mode for its own page."""
from __future__ import annotations

import numpy as np

# input columns (decisions._game): 0-4 game state, 5-9 music state, 10 crowd, 11 arrival, 12 kills, 13 attack, 14 tension,
# 15 presence, 16 level, 17 rest; 25.. the mix it hears is taken from the caller
QUIET = (("the enemies around the player", {10: 0.0, 15: 0.0, 16: 0.0}),
         ("more enemies arriving", {11: 1.0}),
         ("the kills", {12: 0.0}),
         ("how hard they're being hit", {13: 0.0, 14: 0.0}),
         ("the kind of fight", {0: 1.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 1.0, 6: 0.0, 7: 0.0, 8: 0.0, 9: 0.0}))
BAD = {"netted": "the player is netted", "pounced": "a hound has the player pinned", "mutant_charged": "a mutant has the player",
       "knocked_down": "the player is down", "last_wound": "the player is on their last wound",
       "catapulted": "the player got thrown", "consumed": "a beast of Nurgle has the player", "warp_grabbed": "a daemonhost has the player"}


def drivers(net, x0, mk0, e0, mu, sd, past, music):
    """[(input, how much it adds to the move urge now)], strongest first. x0: the "keep playing" row (T, F) before scaling;
    music = the columns of the mix it hears."""
    import torch
    rows = [x0]
    for _, cols in QUIET:
        y = x0.clone()
        for c, v in cols.items():
            y[:, c] = v
        rows.append(y)
    y = x0.clone()
    y[:, music] = mu[music]
    rows.append(y)
    X = torch.stack(rows)
    n = len(rows)
    mk = mk0[None].expand(n, -1)
    with torch.no_grad():
        go = net(((X - mu) / sd) * mk[..., None] * past, mk, e0[None].expand(n, -1), both=True)[1].float().cpu().numpy()
    names = [q[0] for q in QUIET] + ["what the song is doing"]
    d = [(nm, round(float(go[0] - g), 2)) for nm, g in zip(names, go[1:])]
    return sorted(d, key=lambda z: -abs(z[1]))


def see(rows, boss: bool) -> str:
    """The fight in one or two sentences, from the rows the net is fed (past only)."""
    r = rows[-1]
    now = r["t"]
    foe = [(q["t"], q["foe20"]) for q in rows if now - q["t"] <= 10]
    f = r["foe20"]
    before = float(np.mean([v for t, v in foe if now - t >= 4] or [f]))
    out = []
    n = f"{f:.0f} enem{'y' if round(f) == 1 else 'ies'} close"
    if boss:
        out.append("A boss is up" + (f", with {n}" if f >= 3 else "") + ".")
    elif f >= 25:
        out.append(f"The player is in a horde: {n}.")
    elif f >= 12:
        out.append(f"Big fight: {n}.")
    elif f >= 5:
        out.append(f"A fight: {n}.")
    elif f >= 1:
        out.append(f"Only {n}.")
    else:
        out.append("It's quiet, nobody close.")
    if f - before >= 6:
        out.append("That just jumped up.")
    elif before - f >= 6:
        out.append("It's thinning out.")
    if r["eta5"] <= 8 and f < 12:
        out.append(f"More on the way, about {max(1, r['eta5']):.0f} s out.")
    if r["kills"] >= 12:
        out.append(f"They're tearing through them ({r['kills']:.0f} kills in 5 s).")
    return " ".join(out)


def unseen(states: dict, params: dict, boss: bool) -> str:
    out = []
    p = BAD.get(str(states.get("player_state")))
    if p:
        out.append(p)
    try:
        if not boss and params.get("boss_near"):
            out.append("a boss is near but not fighting yet")
        if float(params.get("team_down", 0) or 0) >= 1:
            out.append("someone on the team is down")
    except (TypeError, ValueError):
        pass
    return "; ".join(out)


def _move(name: str, kind: str, song: str | None, fight: bool = False) -> str:
    if name.startswith("dj: "):
        k, bars = name[4:].rsplit(" ", 2)[0], name.rsplit(" ", 2)[1]
        return {"drums out": "Dropping the drums", "melody only": "Dropping to just the melody",
                "beat only": "Dropping to just the beat", "drums build": "Stripping it down to the drums"}.get(k, k) + \
            f" for {bars} bar{'' if bars == '1' else 's'}, then slamming it all back in."
    if kind == "stem remix":
        return "Pulling the melody out for a bit, so it can come back in."
    if kind == "jump point":
        return "Jumping to another spot in this song that lines up."
    if kind == "own build/bridge":
        return "Using this song's own build-up to land on its next big part." if fight else \
            "Going into this song's own build-up, ready for the next fight."
    if kind.startswith("in-song"):
        if " hot " in name:
            return "Blending to a bigger part of this song."
        return "Blending to a calmer part of this song." if " calm " in name else "Going back round to the start of this part."
    return f"Changing the song{' to ' + song if song else ''}."


def _levels(v) -> str:
    top, lay, dr = v
    w = lambda x: "up full" if x >= 0.9 else f"at {round(x * 100)}%"
    if min(v) >= 0.9:
        return "everything up full"
    return f"melody {w(top)}, bass {w(lay)}, drums {w(lay * dr)}"


def say(tr: dict, rows, states, params, boss, rode=None, room=None, song=None, drv=None, rule=None) -> dict:
    out, go, th = tr["out"], tr["go"], tr["theta"]
    best = tr["top"][0] if tr.get("top") else None
    if out == "MOVE":
        act = _move(tr["pick"], tr["kind"], song, bool(tr.get("fight")))
        why = {"ending": "This song is running out, so it has to move on.",
               "overdue": "This song has been on longer than its own length, so it's time for another.",
               "ease": "The fight let go: the peak lost its drums, and this leads on from there.",
               "peak": "A boss needs the biggest part of a song, and this wasn't it.",
               "fit": "This song has no intense part, and the fight needs one.",
               "asked": f"The music has to match the button that was pressed, and this scored best of {tr['n']} options."}.get(rule) or \
            f"My own call: the urge to move ({go}) beat the bar ({th}), and this scored best of {tr['n']} options."
    elif out == "cooldown":
        act = "I want to make a move, but I only just made one."
        why = f"{tr['cool']:.0f} s of waiting left." if tr["cool"] > 0 else "Still settling."
    elif out == "stems only":
        act, why = "Letting the last move play out.", "I don't start a new move on top of one that's still going."
    elif out == "stay picked":
        act, why = "Staying right here.", "I felt like moving, but nothing scored better than what's playing."
    else:
        act = "Leaving the song alone."
        why = f"The urge to move ({go}) is under the bar ({th})."
        if tr.get("gate") is False and best and best[1] not in ("stem remix", "jump point", "own build/bridge") and \
                not str(best[1]).startswith("in-song"):
            why += " I'd like another song best, but it's too early to change."
    if room:
        act += " Opening every channel up: the song itself just dropped out here." if room == "hole" else \
            " Leaving the channels open: the song is already doing its own drop here."
    elif rode is not None:
        act += f" Easing the mix: {_levels(rode)}."
    r = {"see": see(rows, boss), "react": act, "why": why, "unseen": unseen(states, params, boss)}
    if drv:
        r["drivers"] = [list(d) for d in drv if abs(d[1]) >= 0.05][:3]
    return r
