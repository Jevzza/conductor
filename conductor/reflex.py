"""Reactions to single moments, without waiting for the net (2026-12-13, G2).

User: "you get picked up by an enemy, or you see an enemy for the first time, or all of a sudden there's a big crowd, or
you go down, we play the big hit sound ... when you step away from the crowd for a moment and then come back, we insert a
little mini bridge." + anticipation: a riser starts before a crowd is there, so the hit lands as it arrives.

Moments: telemetry -> moments. Reflex: a moment -> parts of the playing song laid over it on the next beat (accents.py)
plus a lane of stem caps / floors on top of what the net rides (LocalPlayer.accent). The net knows nothing of it and is
never overruled for longer than the moment lasts.
"""
from __future__ import annotations

import bisect
import json
import os
import threading
from collections import deque

GRABS = ("pounced", "netted", "mutant_charged")
CROWD, FEW = 12, 4                    # enemies within 20 m: a crowd / next to nobody
COMING, ETA_10, ETA_20 = 20, 6.0, 8.0    # a crowd is on its way: right 85 % of the time, 1.5-3.5 s ahead (297 min measured)
KILLS = 22                            # kills in 5 s: only the biggest bursts
BACK_S = 15.0
# moment -> importance. A bigger one may cut in right after a smaller one; otherwise GAP s between two
PRIO = {"dead": 10, "down": 9, "boss": 8, "horde": 7, "beaten": 5, "grabbed": 7, "thrown": 6, "crowd": 6, "back": 6, "up": 6, "freed": 6,
        "special new": 5, "special": 4, "elites": 4, "coming": 3, "cleared": 3, "kills": 2, "felled": 5, "felled elite": 3}
GAP, GAP_OVER = 4.0, 1.0
# 2026-12-14 user: "everything can't be treated with the same weight". Major: song changes, long blends, anything. Medium: a
# short insert or a layer within ~2 s. Minor: a layer now and then, or nothing. A crowd after QUIET s without one comes from
# calm (major); a clear after a crowd that held CROWD_HELD s goes back to calm (major), a shorter one is stepping away.
MEDIUM = ("grabbed", "thrown", "down", "dead", "crowd", "elites", "special new", "felled")
QUIET, CROWD_HELD = 45.0, 20.0
CLOSE = 15.0                              # m: a special / elite is a moment only this close to the player
# 2026-12-17 user: a hit is earned by the importance of a kill ("a special after a whole bunch of lesser ones"), never by
# damage. The mod now logs every kill with its enemy type; a special / monster / elite going down is the moment
# "felled". Off until a net has been trained with it (it would get moments it never learned).
KILL_MOMENTS = os.environ.get("CONDUCTOR_KILL_MOMENTS", "0") == "1"
# 2026-12-21 user (approved; three real missions had 4-8 "felled" a minute, 70 % of all medium / major moments): only a special
# that stands out - "a special after a whole bunch of lesser ones", isolated, close by. No special died near the player in the
# STAND_S before it (one of several in a row is not it) and STAND_LESSER+ ordinary enemies were killed since. A monster always
# counts. The other specials are the minor "felled elite". Off until a net has been trained with it (it goes in the switch file).
KILL_STANDOUT = os.environ.get("CONDUCTOR_KILL_STANDOUT", "0") == "1"
STAND_S, STAND_LESSER = 15.0, 5
# 2026-12-21 user: a horde is worked out from the enemy counts alone, so it works in any game (the numbers are the game
# profile's "horde"; Darktide's were tuned against its own horde signal, which nothing here reads). A horde: `near`+ enemies
# within 20 m, up by `rise`+ within `within_s`; the next one once `over` or fewer are left. "horde": major when it is the first
# after QUIET s without a crowd, medium mid-fight; "beaten": FEW or fewer left for BEATEN_S after a horde, major when the fight held CROWD_HELD s, else minor. A smaller crowd
# is medium, its end minor; numbers going up and down in a fight are no moment. `sounds`: event names of the game's own horde
# warning, if it has one - an extra "coming", never needed. Off until a net has been trained with it (it goes in the switch file).
HORDE_COUNT = os.environ.get("CONDUCTOR_HORDE_COUNT", "0") == "1"
HORDE = {"near": 20, "rise": 16, "within_s": 6.0, "over": 8, "sounds": []}
BEATEN_S = 2.0
TIERS = ("major", "medium", "minor")


def horde_of(profile: str | None = None) -> dict:
    """The "horde" numbers and warning sounds of a game profile (default: the Darktide one)."""
    p = profile or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "profiles", "darktide.json")
    try:
        d = json.load(open(p, encoding="utf-8")).get("horde") or {}
    except (OSError, ValueError):
        d = {}
    return {**HORDE, **{k: v for k, v in d.items() if k in HORDE}}


_HORDE: dict = {}


class Moments:
    """Feed it every event (add) and call tick; both return the moments that just began."""

    def __init__(self):
        self.p, self.state, self.foe = {}, None, deque()
        self.last, self.kinds, self.seen = {}, set(), {}
        self.elites, self.stepped, self.warn = deque(), None, 0
        self.hist = deque(maxlen=64)          # [(time, name, tier)] of every moment, for the net
        self.crowd_at, self.crowd_from = -1e9, None
        self.near = deque()                                 # HORDE_COUNT: [(time, enemies within 20 m)], the last few seconds
        self.armed, self.in_horde, self.crowded, self.low_at, self.few_at, self.crowd_was = True, False, False, None, None, -1e9
        self.special_at, self.lesser = -1e9, STAND_LESSER   # KILL_STANDOUT: the last special down near me, ordinary kills since

    horde = None                          # HORDE_COUNT: another game's numbers (horde_of); None = the Darktide profile's
    sight = None                          # the net's foresight (nn/foresee.Sight); None = the hand rule below

    def _new(self, now, name, gap):
        if now - self.last.get(name, -1e9) < gap:
            return []
        self.last[name] = now
        self.hist.append((now, name, self.tier(name, now)))
        if name in ("crowd", "back", "horde"):
            if now - self.crowd_at > 10.0:                # (a horde passes through "crowd" on its way up: one rise)
                self.crowd_was = self.crowd_at
            self.crowd_at = now
            if self.crowd_from is None:
                self.crowd_from = now
        elif name in ("cleared", "beaten"):
            self.crowd_from = None
        return [name]

    def tier(self, name, now) -> str:
        if name == "horde":
            return "major" if now - (self.crowd_at if now - self.crowd_at > 10.0 else self.crowd_was) >= QUIET else "medium"
        if name == "beaten":                              # as "cleared" always was: a short one is stepping away
            return "major" if self.crowd_from is not None and now - self.crowd_from >= CROWD_HELD else "minor"
        if HORDE_COUNT and name in ("crowd", "cleared"):
            return "medium" if name == "crowd" else "minor"
        if name == "boss" or name == "crowd" and now - self.crowd_at >= QUIET:
            return "major"
        if name == "cleared":
            return "major" if self.crowd_from is not None and now - self.crowd_from >= CROWD_HELD else "minor"
        return "medium" if name in MEDIUM else "minor"

    def reset(self):
        self.__init__()

    def add(self, kind: str, d: dict, now: float) -> list[str]:
        if kind == "state" and d.get("group") == "player_state":
            was, self.state = self.state, d.get("value")
            v = self.state
            if v == was:
                return []
            if v in GRABS:
                return self._new(now, "grabbed", 3)
            if v == "catapulted":
                return self._new(now, "thrown", 6)
            if v == "knocked_down":
                return self._new(now, "down", 5)
            if v == "dead":
                return self._new(now, "dead", 5)
            if was == "knocked_down":
                return self._new(now, "up", 5)
            if was in GRABS:
                return self._new(now, "freed", 3)
        elif KILL_MOMENTS and kind == "game" and d.get("event") in ("kill", "enemy_down"):
            k = d.get("kind")
            if d.get("event") == "enemy_down" and (not d.get("dead") or float(d.get("dist") or 99) > CLOSE):
                return []
            if KILL_STANDOUT and k in ("special", "monster", "horde", "other"):
                return self._standout(k, d, now)
            if k in ("special", "monster"):
                return self._new(now, "felled", 1.5)
            if k == "elite":
                return self._new(now, "felled elite", 1.5)
        elif kind == "game" and d.get("event") in ("enemy_near", "enemy_close") and float(d.get("dist") or 99) <= 45:
            k, b = d.get("kind"), d.get("breed")
            if k == "monster":
                return self._new(now, "boss", 60)
            # 2026-12-15 user: "anything that has the music reacting should only be within the distance of the player ...
            # further away ... it just doesn't feel like it's reacting to anything". enemy_near is the spawn (15-60 m, often
            # unseen); enemy_close (mod, newer recordings) is the group reaching the player.
            if float(d.get("dist") or 99) > CLOSE:
                return []
            if k == "special":
                fresh, again = b not in self.kinds, now - self.seen.get(b, -1e9) <= 60
                self.kinds.add(b)
                self.seen[b] = now
                return [] if again else self._new(now, "special new", 8) if fresh else self._new(now, "special", 8)
            if k == "elite":
                for _ in range(max(1, int(d.get("n") or 1))):
                    self.elites.append(now)
                while now - self.elites[0] > 4.0:
                    self.elites.popleft()
                if len(self.elites) >= 2:
                    return self._new(now, "elites", 25)
        elif HORDE_COUNT and kind == "sound":
            if any(x in str(d.get("event")) for x in self._cfg()["sounds"]) and \
                    now - max(self.last.get(k, -1e9) for k in ("crowd", "back", "horde")) >= 8:
                return self._new(now, "coming", 14)
        elif kind == "param" and isinstance(d.get("value"), (int, float)):
            n, v = d.get("name"), float(d["value"])
            was = self.p.get(n)
            self.p[n] = v
            if n == "kills_5s" and v >= KILLS and (was or 0) < KILLS:
                return self._new(now, "kills", 45)
            if n == "foe_20" and HORDE_COUNT:
                return self._count(v, now)
            if n == "foe_20":
                self.foe.append((now, v))
                while now - self.foe[0][0] > 4.5:
                    self.foe.popleft()
                old = [x for _, x in self.foe]
                if v >= CROWD and min(old) <= FEW:
                    self.foe.clear()
                    back = self.stepped is not None and now - self.stepped <= BACK_S
                    self.stepped = None
                    return self._new(now, "back" if back else "crowd", 8)
                if v <= FEW and max(old) >= CROWD:
                    self.foe.clear()
                    self.stepped = now
                    return self._new(now, "cleared", 8)
        return []

    def _cfg(self) -> dict:
        if self.horde is None and not _HORDE:
            _HORDE.update(horde_of())
        return self.horde or _HORDE

    def _count(self, v, now) -> list[str]:
        """HORDE_COUNT: the enemy count changed (v), or time passed (None)."""
        c, q = self._cfg(), self.near
        if v is not None:
            q.append((now, v))
        if not q:
            return []
        while len(q) > 1 and q[1][0] <= now - c["within_s"]:   # the count that held at the window's start stays: only changes come
            q.popleft()
        v = q[-1][1]
        self.low_at = None if v > c["over"] else self.low_at or now
        self.few_at = None if v > FEW else self.few_at or now
        if self.low_at is not None and now - self.low_at >= BEATEN_S:
            self.armed = True
        least = min(x for _, x in q)
        back = self.stepped is not None and now - self.stepped <= BACK_S
        if self.armed and v >= c["near"] and v - least >= c["rise"]:
            self.armed, self.in_horde, self.stepped = False, True, None
            self.last["crowd"] = now
            return self._new(now, "back" if back else "horde", 8)
        if self.few_at is not None and now - self.few_at >= BEATEN_S:
            was, self.crowded = self.crowded, False
            if self.in_horde or was:
                name, self.in_horde, self.stepped = "beaten" if self.in_horde else "cleared", False, now
                return self._new(now, name, 8)
        if v >= CROWD and least <= FEW and not self.crowded:
            self.crowded = True
            if not self.in_horde:
                self.stepped = None
                return self._new(now, "back" if back else "crowd", 8)
        return []

    def _standout(self, k: str, d: dict, now: float) -> list[str]:
        """KILL_STANDOUT. "kill" is the player's own at any distance and says no distance: it counts the ordinary ones. A
        special's end is taken from "enemy_down" (within CLOSE, whoever killed it), or from a user's hit mark (standin)."""
        if d.get("event") == "kill" and not d.get("standin"):
            if k in ("horde", "other"):
                self.lesser += 1
            return self._new(now, "felled", 1.5) if k == "monster" else []
        if k == "monster" or d.get("standin"):
            return self._new(now, "felled", 1.5)
        if k != "special":
            return []
        out = now - self.special_at >= STAND_S and self.lesser >= STAND_LESSER
        self.special_at, self.lesser = now, 0
        return self._new(now, "felled" if out else "felled elite", 1.5)

    def tick(self, now: float) -> list[str]:
        """The crowd that isn't here yet. Called ~10 x a second; it has to hold for half a second."""
        if HORDE_COUNT:
            now_ = self._count(None, now)
            if now_:
                return now_
        g = self.p.get
        on = g("foe_20", 0) <= 6 and ((g("eta_10", 99) <= ETA_10 and g("foe_coming", 0) >= COMING) or g("eta_20", 99) <= ETA_20)
        if self.sight is not None:
            on = g("foe_20", 0) <= 6 and self.sight.chance("arrival 10s") >= self.sight.at
        if not on:
            self.warn = 0
            return []
        self.warn = self.warn or now
        if now - self.warn < 0.5 or now - max(self.last.get("crowd", -1e9), self.last.get("back", -1e9), self.last.get("horde", -1e9)) < 8:
            return []
        return self._new(now, "coming", 14)

    def here(self) -> bool:
        return self.p.get("foe_20", 0) >= 7 or self.p.get("eta_5", 99) <= 2.0


NO_DRUMS = (1, 1, 0, 1, 1, 0, 1)         # the part carries on at full level without its drums
OPEN = (1, 1, 1, 0, 0, 0, 1)             # caps melody / drums+bass / drums, floors the same, whole music
FULL = (1, 1, 1, 1, 1, 1, 1)             # every stem in, whatever the net has down


class Reflex:
    LEAD = 0.18                           # s to the beat at the least: a part fades in over the 80 ms before it

    def __init__(self, player, say=None, log=None):
        self.pl, self.say, self.log = player, say or (lambda *a: None), log or (lambda *a: None)
        self.m = Moments()
        self.last_t, self.last_p = -1e9, 0
        self.hold = None                  # {"what", "until", "deck"}: the music stays thin until something ends it
        self.land = None                  # {"at": output frame, "deck"}: a riser on its way
        self.entry = None                 # the intense part is coming in without its drums: {"path", "sw", "set"}
        self.n = 0
        self.bank, self.bank_for, self._loading = {}, None, None
        self.rules = False                # 2026-12-15 audit: no hand-written answers; the net plays every layer / insert

    # ── the song's parts, read ahead of time ──
    def _prepare(self, track):
        if track is None or track.path in (self.bank_for, self._loading):
            return
        self._loading = path = track.path

        def run():
            try:
                from . import accents, sections
                sections.load()
                b = accents.load(path)
                if accents.crash_on():                       # 2026-12-17: a hit is a crash of the song, swelling in
                    b["crash"] = accents.crashes(path)
                for kind, v in b.items():
                    for p in v:
                        y = self.pl._part(p["file"])
                        if kind in ("hit", "big") and y is not None:      # its hardest smack is what lands on the bar
                            x = accents.strike(y, int(p["lead"] * self.pl.SR), 0.06)
                            if x is not None and x / self.pl.SR > p["lead"]:
                                p["lead"] = x / self.pl.SR
                self.pl._drums_for(track)                   # so the drums can leave at once
            except Exception as e:
                print("accents: no parts for", track.title, "-", e, flush=True)
                b = {}
            self.bank, self.bank_for = b, path
            if self._loading == path:
                self._loading = None
        if getattr(self, "at_once", False):                  # a replay (net_director.snippet) runs many times faster than the
            run()                                            # game: loaded on the side, a new song had no hits for 15-30 s of it
        else:
            threading.Thread(target=run, daemon=True).start()

    def _pick(self, *kinds):
        for k in kinds:
            v = self.bank.get(k) or []
            if v:
                self.n += 1
                return v[self.n % min(3, len(v))]
        return None

    # ── time ──
    def _grid(self, c, unit):
        """Output frames of the coming beats / bars (12 s), through a loop if one is on."""
        t, SR = c["track"], self.pl.SR
        b = t.beats or []
        if unit == "bar" and t.downbeats:
            g = t.downbeats
        elif unit == "half":
            g = sorted(list(b) + [(x + y) / 2 for x, y in zip(b, b[1:]) if y - x < 1.2])
        else:
            g = b
        if not g:
            return []
        pos, out = c["pos"], []
        hi = c["loop"][1] if c["loop"] else pos + 12
        i = bisect.bisect_left(g, pos)
        while i < len(g) and g[i] < min(hi, pos + 12):
            out.append(c["f"] + int((g[i] - pos) * SR))
            i += 1
        if c["loop"] and hi < pos + 12:
            a = c["loop"][0] - c["loop"][2]               # the loop comes back in here, at song time `hi`
            i = bisect.bisect_left(g, a)
            while i < len(g) and g[i] - a + hi < min(pos + 12, hi + hi - a):
                out.append(c["f"] + int((g[i] - a + hi - pos) * SR))
                i += 1
        if c["switch"] is not None:                        # past a waiting switch the beats are another song's
            end = c["f"] + int(c["switch"] * SR)
            out = [x for x in out if x <= end]
        return out

    def _next(self, c, unit, after=0.06, by=None):
        """The next `unit` at least `after` s away; with by: no later than that, else the next beat."""
        lo = c["f"] + int(after * self.pl.SR)
        x = next((f for f in self._grid(c, unit) if f >= lo), None)
        if by is not None and (x is None or x > c["f"] + int(by * self.pl.SR)):
            x = next((f for f in self._grid(c, "beat") if f >= lo), None)
        if unit == "bar" and x is not None and x > c["f"] + 5 * self.pl.SR:
            x = None                                           # a hole in the song's bar grid: too late to be an answer
        if x is None and c["switch"] is not None and c["switch"] >= after:
            x = c["f"] + int(c["switch"] * self.pl.SR)         # the new part's own downbeat comes first
        return x                                               # None: no beat to land on, so nothing is played

    def _snap(self, c, at):
        """From the beat grid onto the song's drums. 2026-12-13 user: "big hits are still not landing quite right on the
        bars": taking the loudest drum within 45 ms of this one beat jumped +-30 ms from hit to hit. The grid's offset is the
        song's, not the beat's: the middle one of the bar lines around it."""
        from .accents import strike
        SR = self.pl.SR
        i = int(c["pos"] * SR) + at - c["f"]
        if c["loop"] and i >= c["loop"][1] * SR:
            i -= int((c["loop"][1] - c["loop"][0] + c["loop"][2]) * SR)
        if c["switch"] is not None and at >= c["f"] + int(c["switch"] * SR) - int(0.02 * SR):
            return at                                      # that beat belongs to the next song
        src = c["drums"] if c["drums"] is not None and not c["built"] else c["data"]
        g = c["track"].downbeats or c["track"].beats or []
        k = bisect.bisect_left(g, i / SR)
        w, off = int(0.15 * SR), []
        for t in g[max(0, k - 6):k + 6]:
            a = int(t * SR) - w
            if a < 0 or a + 2 * w > len(src):
                continue
            x = strike(src[a:a + 2 * w], w, 0.045)
            if x is not None:
                off.append(x - w)
        return at + sorted(off)[len(off) // 2] if len(off) >= 4 else at

    # ── moves ──
    def _shot(self, part, at, now=None):
        st = at - int(part["lead"] * self.pl.SR)
        if now is not None and st < now:                   # its lead-in would start in the past: come in part-way through it
            return (part["file"], now, round((now - st) / self.pl.SR, 4), 1.0)
        return (part["file"], st, 0.0, 1.0)

    def _hit(self, c, at, big, after=OPEN, hold=0.0, ease=0.5, shots=(), pts=()):
        """The hit on `at`, laid over the music, then `after`. 2026-12-13 user: no volume ducking in answer to the game
        unless it spans whole bars - the music used to dip for the half beat before a hit and under it."""
        SR = self.pl.SR
        at = self._snap(c, at)
        p = self._pick("crash", "big", "hit") if self.bank.get("crash") else self._pick("big", "hit") if big else self._pick("hit", "big")
        shots = list(shots) + ([self._shot(p, at, c["f"] + int(0.02 * SR) if "_crash" in p["file"] else None)] if p else [])
        pts = list(pts)
        pts.append((at, tuple(after), 0.03))
        if hold:
            pts.append((at + int(hold * SR), OPEN, ease))
        self.pl.accent(shots, pts, cut=True)
        return bool(p)

    def _thin(self, want):
        """The lane for a thinned-out stretch, checked against the song: what stays has to carry it."""
        left = self.pl.left_over(3.0)
        if left is None:
            return None
        rhythm, rest, undrummed = left
        if want == "ease":                                 # the peak goes on without its drums, if it has enough else
            return NO_DRUMS if undrummed is not None and -9 < undrummed < -0.3 else None
        if want == "bridge":                               # melody on its own; if there is none, drums + bass on their own
            return (1, 0, 0, 1, 0, 0, 1) if rest > -8 else (0, 1, 1, 0, 1, 1, 1) if rhythm > -8 else None
        if want == "grabbed":                              # no drums, the rest pushed back
            return (.7, .8, 0, .5, .6, 0, 1) if max(rest, rhythm) > -9 else None
        return (.6, 0, 0, .5, 0, 0, 1) if rest > -10 else (0, .5, .3, 0, .4, .2, 1)    # down

    def _release(self, c, why):
        if self.hold is not None:
            self.hold = None
            self.pl.accent((), [(c["f"] if c else 0, OPEN, 0.4)])
            self.log(why, "music back", 0.0)

    def stop(self):
        """Out of the mission, cutscene, silence: nothing may hang."""
        if self.hold is not None or self.land is not None:
            self.hold = self.land = None
            self.pl.accent((), [(0, OPEN, 0.3)], cut=True)

    def _cut(self, c, src, t, dur, fin, fout, tag):
        """A piece of the playing song (src: its mix or a stem of it) from song time t, faded, as a wav the player (and the
        action-log rebuild) can load. Cut once, named by song, place and length."""
        import os
        import numpy as np
        import soundfile as sf
        from .accents import OUT
        from .analysis import cache_key
        SR = self.pl.SR
        d = os.path.join(OUT, "net")
        f = os.path.join(d, f"{cache_key(c['track'].path)}_{tag}_{int(t * 1000)}_{int(dur * 1000)}.wav")
        if not os.path.exists(f):
            a, n = int(t * SR), int(dur * SR)
            if a < 0 or a + n > len(src):
                return None
            y = np.array(src[a:a + n], np.float32)
            fi, fo = int(fin * SR), int(fout * SR)
            if fi:
                y[:fi] *= np.sin(np.linspace(0, np.pi / 2, fi, dtype=np.float32))[:, None]
            if fo:
                y[-fo:] *= np.cos(np.linspace(0, np.pi / 2, fo, dtype=np.float32))[:, None]
            os.makedirs(d, exist_ok=True)
            sf.write(f + ".tmp.wav", y, SR, subtype="FLOAT")
            os.replace(f + ".tmp.wav", f)
        return f

    # ── CONDUCTOR_INSERT_OVER_BLEND: an insert / hook on top of a built or waiting blend (pass 23) ──
    def _over_blend_ok(self, name: str, c) -> bool:
        """May this insert go over the blend? Flag on, and its piece is not sung: the blend can have either song's voice
        in it (routes._VoxGuard keeps those two apart), so a sung piece on top could stack a third - never two vocals at
        once (vocals.py). A piece with no singing in it is always fine."""
        from .nn import state_in as SI
        if not SI.insert_flag():
            return False
        try:
            import numpy as np
            from . import vocals
            t_src = float(name.split(" @", 1)[1].split("s", 1)[0])
            db = c["track"].downbeats or []
            bar = float(np.median(np.diff(db))) if len(db) > 8 else 4 * c["track"]._period()
            L = float(name.split("s ", 1)[1].split("s", 1)[0]) if name.startswith("layer hook") else int(name.split(" ")[1]) * bar
            return not vocals.insert_sung(c["track"], t_src, L)
        except Exception:
            return False

    def _song_view(self, c):
        """The clock with the song's own decoded audio where the playing deck holds a built blend: the insert is cut from the
        song `c["track"]` (the one the net named its piece in: the incoming song once the blend deck is current, the
        outgoing one while the switch still waits), never from the blend's rendered audio. The deck, the blend and its
        timing are not touched (read-only). None only if the song cannot be decoded."""
        try:
            clean = self.pl._decode(c["track"].path)
        except Exception:
            return None
        if clean is None:
            return None
        v = dict(c)
        v["data"], v["built"] = clean, False
        v["shifted"] = len(clean) != len(c["data"])               # a glide moved the built audio: the cut is by song time
        # (still right), but the deck's frames are not the song's, so the drum snap is skipped (the bar grid is used)
        return v

    def play_net(self, name: str, now: float):
        """The net's layer / insert (its name from tiers.moves), on the playing song's grid. (what, seconds to it) or None."""
        import numpy as np
        c = self.pl.clock()
        if c is None or self.bank_for != c["track"].path or not c["track"].beats or c["left"] < 3.0:
            return None
        SR, per = self.pl.SR, c["track"]._period()
        db = c["track"].downbeats or []
        bar = float(np.median(np.diff(db))) if len(db) > 8 else 4 * per
        move = at = None
        if name.startswith("layer stinger"):                          # the song's own downed / died moment, on the bar
            from .stingers import load as load_stingers
            ev = "died" if " died " in name else "downed"
            bank = load_stingers(c["track"].path)
            s = bank.get(ev) or bank.get("died" if ev == "downed" else "downed")
            if not (s and s.get("file")) or not self.pl.stinger(s["file"], duck=0.9, bar=True):
                return None
            self.log("net", "stinger " + ev, 0.0)
            return ("its " + ev + " stinger", 0.0)
        if name.startswith(("layer hit", "layer big hit")):
            big = name.startswith("layer big")
            at = self._next(c, "bar" if big else "beat", self.LEAD)
            if at is None or not self._hit(c, at, big):
                return None
            move = "big hit" if big else "hit"
        elif name.startswith("layer fill"):
            p = self._pick("fill")
            bars = [f for f in self._grid(c, "bar") if f >= c["f"] + int(0.1 * SR)][:2]
            if not (p and c["stems"] and not c["built"] and len(bars) == 2 and bars[1] - c["f"] <= (p["lead"] + 2.5) * SR):
                return None
            at = bars[1]
            self._hit(c, at, False, shots=[self._shot(p, at)], pts=[(bars[0], (1, 1, 0, 0, 0, 0, 1), 0.02)])
            move = "drum fill into a hit"
        elif name.startswith("layer riser"):
            p = self._pick("riser")
            g = [f for f in self._grid(c, "bar") if p and c["f"] + 1.3 * SR <= f <= c["f"] + min(5.0, p["lead"]) * SR]
            if p is None or c["switch"] is not None or not g:
                return None
            at = min(g, key=lambda f: abs(f - c["f"] - 2.5 * SR))
            st = c["f"] + int(0.08 * SR)
            self.pl.accent([(p["file"], st, round(max(0.0, p["lead"] - (at - st) / SR), 4), 1.0)], [(st, OPEN, 0.05)], cut=True)
            self.land = {"at": at, "deck": c["deck"]}
            move, at = f"riser, lands in {(at - c['f']) / SR:.1f} s", st
        elif name.startswith(("layer hook", "insert")) and " @" in name:
            over = bool(c["built"] or c["switch"] is not None)       # a blend is built or waiting to start
            if c["loop"] or (over and (name.startswith("layer hook") or not self._over_blend_ok(name, c))):   # hooks: not over a blend (as before)
                return None
            t_src = float(name.split(" @", 1)[1].split("s", 1)[0])
            at = self._next(c, "bar", 0.6)
            if at is None:
                return None
            if over:
                c = self._song_view(c)                                # the song's own audio, not the blend's
                if c is None:
                    return None
            if not c.get("shifted"):
                at = self._snap(c, at)
            if name.startswith("layer hook"):
                if c["rhythm"] is None:
                    return None
                L = float(name.split("s ", 1)[1].split("s", 1)[0])
                from .pcm import Minus
                top = Minus(c["data"], c["rhythm"])
                f = self._cut(c, top, t_src, L + 0.4, 0.05, 0.4, "hook")
                if f is None:
                    return None
                self.pl.accent([(f, at, 0.0, 1.0)], [(at - int(0.3 * SR), (0.3, 1, 1, 0, 0, 0, 1), 0.3),
                                                     (at + int(L * SR), OPEN, 0.4)], cut=True)
                move = f"its hook over {L / bar:.0f} bar{'s' if L > 1.5 * bar else ''}"
            else:
                L = int(name.split(" ")[1]) * bar
                f = self._cut(c, c["data"], t_src - 0.5, 0.5 + L + 0.3, 0.5, 0.3, "insert")
                if f is None:
                    return None
                a0 = at - int(0.5 * SR)
                self.pl.accent([(f, a0, 0.0, 1.0)], [(a0, (1, 1, 1, 0, 0, 0, 0.2), 0.5), (at + int(L * SR), OPEN, 0.3)], cut=True)
                move = f"insert: {name.split(' -> ')[0].split(' bar ')[1]} part for {name.split(' ')[1]} bar"
        if move is None:
            return None
        self.last_t = now
        self.say("net", move)
        self.log("net", move, (at - c["f"]) / SR)
        return move, (at - c["f"]) / SR

    # ── the director's side (net_director): a peak is left through its own drumless stretch, and entered through one ──
    def easing(self, now) -> bool:
        """The peak plays without drums and the fight is still away: time to move to a bridge / breakdown / build."""
        h = self.hold
        return h is not None and h["what"] == "ease" and now - h["since"] >= 2.0 and self.m.p.get("foe_20", 0) <= 6

    def thinned(self) -> bool:
        return self.hold is not None

    def enter(self, track, now):
        """2026-12-15 audit: the drumless entry into a peak was a hand-written rule. Nothing happens here now."""
        return

    def event(self, kind, d, now, on=True):
        for n in self.m.add(kind, d, now):
            self.log(n, None, None)

    def tick(self, now, on=True):
        """Every pass of the app loop."""
        if not on:
            self.stop()
            return
        c = self.pl.clock()
        if c is None:
            return
        self._prepare(c["track"])
        if self.hold is not None:
            if self.hold["what"] == "ease" and c["switches"] != self.hold["sw"]:
                self._release(c, "moved on")
            elif self.hold["deck"] not in (None, c["deck"]):     # a new song: it comes in whole
                self._release(c, "new song")
            elif now >= self.hold["until"]:
                if self.hold["what"] in ("bridge", "entry"):              # its end is already placed on the bar
                    self.hold = None
                else:
                    at = self._next(c, "bar", 0.1)     # back in on a bar line
                    self.hold = None
                    self.pl.accent((), [(at if at is not None else c["f"], OPEN, 0.05)])
                    self.log("long enough", "music back", 0.0)
        if self.land is not None:                              # the net's riser has played out (2026-12-15: no automatic
            if self.land["deck"] != c["deck"] or c["f"] >= self.land["at"]:    # "riser lands in a big hit" rule any more)
                self.land = None
        for n in self.m.tick(now):
            self.log(n, None, None)
