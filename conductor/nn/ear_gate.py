"""The gate rebuilt from the user's own answers (2026-12-25, listening round 1 + interview; docs/goals.md "Listening round 1").

  drops     every time the music goes down for a moment (drums out, melody only, a breakdown put in): right only while something
            holds the player (grabbed, thrown, down), from its start to its end. Else a miss.
  contact   intense music belongs to a fight the player is in, not to a number of enemies near:
              fight  = hitting or being hit in the last few seconds with enemies near, or a boss at hand   -> an intense part
              wait   = enemies near, no fight yet                                                          -> a medium part (or a build)
              rest   = nobody near and no fight                                                            -> a calm part, a bridge, a build
  kept      a big moment while the music already fits: left alone, or a hit on top, is right.

Measures only (nothing here plays music or changes a net). Information until it agrees with the user's rounds: clips().
  python -m conductor.nn.ear_gate clips RENDERS_DIR ANSWERS ROUND KEY [...]      its verdict on each reviewed clip next to the user's
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from .seam import HERE

PARAMS = ("foe_20", "foe_10", "kills_5s", "player_locked_in_melee", "player_attack_intensity", "toughness", "player_health", "boss_near", "mon_dist")
NEAR = 4.0                                     # this many within 20 m: enemies are near
HOLD_S = 4.0                                   # a fight lasts this long past the last blow
LAND_S = 0.7                                   # a drop-out ends this close to the end of what caused it (about a beat and a half)
SAG_DB = 8.0                                   # bass this far under the render's usual for a second, in a fight: the song is heard as calm
HELD_S = 1.0                                   # held longer than this: the music should show it
ROLE = {"explore": 0, "bridge": 0, "build": 1, "skirmish": 1, "horde": 2, "peak": 2}
INTENSE, MEDIUM, CALM = 2, 1, 0
PASS_FIT = 0.9                                 # a clip passes: fits this much of the time, no drop-out without a reason, every hold shown


def signals(rec: str, a: float, b: float, dt: float = 0.1):
    """The game every dt s from a to b (recording clock): what the mod recorded, held until its next value; the times a state held the player."""
    from .foresee import GRAB
    ts = np.arange(a, b, dt)
    seen, held, on = {k: [(-1e9, 0.0)] for k in PARAMS}, [], None
    with open(rec, encoding="utf-8") as fh:
        for line in fh:
            if '"param"' not in line and '"state"' not in line:
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue
            t = float(d.get("t") or 0)
            if t > b:
                break
            if d["k"] == "param" and d["name"] in seen:
                seen[d["name"]].append((t, float(d["value"])))
            elif d["k"] == "state" and "player" in str(d.get("group")) and "state" in str(d.get("group")):
                g = str(d.get("value")) in GRAB
                if g and on is None:
                    on = t
                elif not g and on is not None:
                    held.append((on, t))
                    on = None
    if on is not None:
        held.append((on, b))
    s = {}
    for k, v in seen.items():
        v = np.array(sorted(v))
        s[k] = v[np.searchsorted(v[:, 0], ts, "right") - 1, 1]
    return ts, s, held


def wanted(ts, s):
    """What should be heard at each time: 2 intense, 1 medium, 0 calm."""
    dt = ts[1] - ts[0]
    drop = lambda v: np.concatenate([[False], np.diff(v) < -0.5])
    kill = np.concatenate([[False], np.diff(s["kills_5s"]) > 0])
    blow = (s["player_locked_in_melee"] > 0) | (s["player_attack_intensity"] >= 10) | kill | drop(s["toughness"]) | drop(s["player_health"])
    near = s["foe_20"] >= NEAR
    last = np.where(blow, np.arange(len(ts)), -10 ** 9)
    recent = (np.arange(len(ts)) - np.maximum.accumulate(last)) * dt <= HOLD_S
    boss = (s["boss_near"] > 0) & recent
    return np.where(recent & near | boss, INTENSE, np.where(near, MEDIUM, CALM)), recent


def bass(path: str, sr: int = 11025):
    """dB of the 30-160 Hz band each second of a render, against its own usual level (what is heard, whatever the part is called)"""
    import subprocess
    import torch
    y = torch.frombuffer(bytearray(subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"], capture_output=True, check=True).stdout), dtype=torch.float32)
    y = y[:len(y) // sr * sr].view(-1, sr)
    X = torch.fft.rfft(y * torch.hann_window(sr), dim=1).abs() ** 2                              # a bin is 1 Hz
    d = 10 * torch.log10(X[:, 30:160].sum(1) + 1e-9)
    return (d - torch.quantile(d, 0.75)).numpy()


def verdict(rep: dict, rec: str, t0: float, a: float, b: float, low=None) -> dict:
    """One stretch [a, b] s of a render that started at t0 on the recording's clock."""
    T = np.array(rep["timeline"], float)
    roles = rep["part roles"]
    ts, s, held = signals(rec, t0 + a, t0 + b)
    want, _ = wanted(ts, s)
    i = np.clip(np.searchsorted(T[:, 0], ts - t0), 0, len(T) - 1)
    want = np.where(T[i, 5] > 0, INTENSE, want)                                   # a boss is there: intense, blows or not (round 2: clips 8, 9)
    part = np.array([ROLE.get(roles[int(p)], 1) if p >= 0 else -1 for p in T[i, 7]])
    fits = np.where(want == INTENSE, part == INTENSE, np.where(want == MEDIUM, part == MEDIUM, part <= MEDIUM))
    sag = 0
    if low is not None:                                                             # round 2, clips 3 and 12: "peak" on paper, no bass for seconds
        in_hold = np.array([any(x <= t <= y + LAND_S for x, y in held) for t in ts])
        lead = np.zeros(len(ts), bool)                                              # leading into another song may take the bass out
        for c in rep["cues"]:
            if c["action"] == "play" and c["same_song"] is False:
                u = t0 + c["t"] + (c.get("delay") or 0)
                lead |= (ts >= u - 1) & (ts <= u + (c.get("dur") or 0) + 1)
        l = low[np.clip((ts - t0).astype(int), 0, len(low) - 1)]
        sag = int(((l <= -SAG_DB) & (want == INTENSE) & ~in_hold & ~lead).sum() * 0.1 + 0.5)
    drops = []
    for x in rep["net moves"]:
        if not (a <= x["at"] < b) or x["kind"] not in ("remix", "insert"):
            continue
        u0, u1 = t0 + x["at"], t0 + max(x["until"], x["at"])
        drops.append({"at": round(x["at"] - a, 1), "what": x["name"][:28], "ok": any(h0 - 0.5 <= u0 <= h1 and abs(u1 - h1) <= LAND_S for h0, h1 in held), "to": u1})
    seen = [(x, y) for x, y in held if y - x >= HELD_S and x < t0 + b and y > t0 + a]
    missed = sum(not any(d["ok"] and x - 0.5 <= t0 + a + d["at"] <= y for d in drops) for x, y in seen)
    good = bool(fits.mean() >= PASS_FIT and not missed and not sag and all(d["ok"] for d in drops))
    return {"pass": good, "held, not shown": missed, "bass gone in a fight, s": sag, "fits": round(float(fits.mean()), 2), "too intense": round(float((part > want).mean()), 2), "too calm": round(float(((part < want) & (part >= 0)).mean()), 2),
            "drops": drops, "drops with no reason": sum(not d["ok"] for d in drops), "held": [(round(x - t0 - a, 1), round(y - t0 - a, 1)) for x, y in held if y > t0 + a and x < t0 + b],
            "wanted": "".join("cmI"[int(v)] for v in want[::10]), "played": "".join("-cmI"[int(v) + 1] for v in part[::10])}


def clips(folder: str, *rounds):
    """rounds: ANSWERS ROUND KEY, three at a time -> how often each gate says what the user said"""
    from . import scoreboard as SB
    stem, B = "darktide_2026-12-14_214214", {}
    start = {(f[:-6], k): a for f, k, a, _ in SB.held_out(SB.parse_set("12x1")[0])}
    rec = os.path.join(HERE, "recordings", stem + ".jsonl")
    for q in range(0, len(rounds), 3):
        A, K, new, old = json.load(open(rounds[q], encoding="utf-8"))[rounds[q + 1]], json.load(open(rounds[q + 2])), 0, 0
        for c in K:
            path = os.path.join(folder, f"{c['net']}_r1_{stem}_m{c['m']}")
            if path not in B:
                rep = json.load(open(path + "_rec.json", encoding="utf-8"))
                from . import goal_check as GC
                g = GC.columns(rep)
                k = SB._masks(g)
                B[path] = rep, bass(path + ".mp3"), g["t"], k["fit_of"](k["part"])
            rep, low, t, fit = B[path]
            a = c["a"] if "a" in c else c["t"] - 13
            v, u = verdict(rep, rec, start[(stem, c["m"])], a, a + 28, low), A[str(c["id"])]
            yes, was = u["expect"] == "yes", bool(fit[(t >= a) & (t < a + 28)].mean() >= 0.85)
            new, old = new + (v["pass"] == yes), old + (was == yes)
            print(f"{'  ' if v['pass'] == yes else 'X '}{rounds[q + 1]} #{c['id']:2d} user {u['expect']:3s} {u['sound']:4s} | gate {'yes' if v['pass'] else 'no ':3s} old {'yes' if was else 'no ':3s} | fits {v['fits']:.2f} bass gone {v['bass gone in a fight, s']} s, bad drops {v['drops with no reason']}, holds missed {v['held, not shown']}")
        print(f"{rounds[q + 1]}: this gate {new} of {len(K)}, old fit line {old} of {len(K)}, always saying no {sum(A[str(c['id'])]['expect'] == 'no' for c in K)}")


if __name__ == "__main__":
    clips(*sys.argv[2:])
