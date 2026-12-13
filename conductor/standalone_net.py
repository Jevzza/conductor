"""Standalone mode played by the Conductor net (2026-12-12). There is no game at the table, so each button is turned into
the telemetry the net was trained on: a made-up fight whose numbers move the way they do in a recorded mission.

  FakeGame       .states / .params / .intent(now), like profile.GameState, from the buttons pressed so far
  TableDirector  the live NetDirector on top of it. In the game the net may take its time; here a button press is
                 answered at once, with a move into a part that fits the button. Whatever it can't do (a song it doesn't
                 know, an error, no net) is the StateDirector, as before.
"""
from __future__ import annotations

import math
import os
import threading
import traceback

import numpy as np

from .net_director import NetDirector
from .profile import Intent
from .states import RANK

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── the made-up game ────────────────────────────────────────────────────────────────────────────────────────────
# Measured on three recorded missions, 2026-12-11 (58 min, every 0.2 s). Middle half (25-75 %) of each stretch:
#              enemies in 20 m   seconds to the next 5   kills in 5 s   attack intensity   tension
#   calm            0 - 0             13 - 99               0 - 2            0 - 0           0 - 0.01
#   fight           6 - 11           1.9 - 9                4 - 12           0 - 3 (11)      0 - 0.3 (0.6)
#   horde          24 - 42             0 - 2.3              8 - 23           0 - 6 (14)      0 - 0.4 (0.7)
#   boss           13 - 34             0 - 5                3 - 10           0 - 9 (18)      0 - 0.3 (0.6)
# (in brackets: the top tenth). A horde goes from a few to 20-40 enemies in 1-3 s; a cleared one is gone in 3-5 s, with the
# kills peaking as it goes and running down over ~8 s. Attack intensity comes in bursts of a second or two; tension
# jumps when the player is hit and runs down by 0.06 a second. "build" = the seconds before a fight: one to three
# enemies close, the next five 4-11 s out.
#                 crowd (middle, swing, how fast s)  kills  bursts (chance a second, size)  hits (chance per 5 s)
GAME = {"calm": dict(foe=(0.15, 0.45, 3.0), kills=0.4, burst=(0.0, 0), hit=0.0, foe40=(2, 3), near=(38, 9)),
        "build": dict(foe=(1.6, 1.4, 3.0), kills=1.5, burst=(0.05, 2), hit=0.0, foe40=(9, 5), near=(17, 4)),
        "fight": dict(foe=(9.5, 5.0, 3.5), kills=7, burst=(0.25, 11), hit=0.22, foe40=(25, 9), near=(6, 4)),
        "horde": dict(foe=(33, 18, 4.5), kills=15, burst=(0.45, 14), hit=0.30, foe40=(59, 15), near=(3.8, 2)),
        "boss": dict(foe=(22, 15, 8.0), kills=6.5, burst=(0.55, 18), hit=0.28, foe40=(54, 12), near=(4, 2.5))}
COMBAT = {"calm": "None", "build": "None", "fight": "normal", "horde": "horde_high", "boss": "boss"}
AGGRO = {"calm": "None", "build": "low", "fight": "medium", "horde": "high", "boss": "high"}
LEVEL = {"calm": ("explore", 0, 0.2), "build": ("explore", 0, 0.3), "fight": ("combat", 1, 0.66),
         "horde": ("combat", 2, 0.85), "boss": ("combat", 3, 1.0)}
# A press means it is happening now, and the net can only see a fight that has begun: the new situation started this long
# ago (the crowd level it reads takes ~4 s to build).
LEAD = 5.0


def _h(k: int, salt: int) -> float:
    """The same 0..1 every time for the same k."""
    x = math.sin(k * 127.1 + salt * 311.7) * 43758.5453
    return x - math.floor(x)


def _smooth(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def _wander(t: float, every: float, salt: int) -> float:
    """-1..1, drifting to a new value every `every` seconds."""
    k = math.floor(t / every)
    a, b = _h(k, salt), _h(k + 1, salt)
    return 2 * (a + (b - a) * _smooth(t / every - k)) - 1


class FakeGame:
    """Every number is a function of time and the presses, so the past can be read as well as the present."""

    def __init__(self):
        self.hist = [(-1e9, "calm")]                 # (since, button)
        self.states, self.params = {}, {}
        self.step(0.0)

    @property
    def state(self) -> str:
        return self.hist[-1][1]

    def press(self, st: str, now: float, lead: float = LEAD) -> float:
        """The situation changes to st. Returns the time it started."""
        t = max(now - lead, self.hist[-1][0] + 0.2)
        self.hist = self.hist[-5:] + [(t, st)]
        return t

    def _at(self, t: float) -> int:
        return next((i for i in range(len(self.hist) - 1, -1, -1) if self.hist[i][0] <= t), 0)

    def _crowd(self, t, i):
        mid, swing, every = GAME[self.hist[i][1]]["foe"]
        v = mid + swing * (0.75 * _wander(t, every, 1) + 0.35 * _wander(t, 1.1, 2))
        if i == 0:
            return v
        age, was = t - self.hist[i][0], self._crowd(t, i - 1)
        return v + (was - v) * (1 - _smooth(age / (2.5 if v > was else 3.5)))

    def _kills(self, t, i):
        v = GAME[self.hist[i][1]]["kills"] * (1 + 0.6 * _wander(t, 5.0, 3))
        if i == 0:
            return v
        age, was = t - self.hist[i][0], self._kills(t, i - 1)
        if v >= was:
            return v + (was - v) * (1 - _smooth(age / 7.0))
        return v + (was - v) * (1 - _smooth((age - 2.0) / 7.0)) + 0.6 * was * math.exp(-((age - 2.0) / 1.5) ** 2)   # the last of them

    def _eta(self, t, st):
        if st in ("calm", "build"):
            every = 7.0 if st == "calm" else 8.0
            k = math.floor(t / every)
            age = t - k * every
            if st == "build":
                return 11.0 - 0.85 * age + 0.5 * _wander(t, 0.7, 4)
            return 99.0 if _h(k, 5) < 0.45 else 16.0 + 14.0 * _h(k, 6) - age + 0.5 * _wander(t, 0.7, 4)
        if _h(math.floor(t / 2.5), 7) < (0.12 if st == "fight" else 0.03):
            return 99.0                                # nobody else on the way for a moment
        mid, swing = {"fight": (4.5, 5.5), "horde": (0.6, 2.4), "boss": (2.0, 4.0)}[st]
        return max(0.0, mid + swing * _wander(t, 2.0, 8))

    def at(self, t: float) -> tuple[dict, dict]:
        i = self._at(t)
        st = self.hist[i][1]
        G = GAME[st]
        foe = max(0, round(self._crowd(t, i)))
        inten = 0.0
        for k in range(math.floor(t) - 2, math.floor(t) + 1):           # bursts: up at once, gone in ~2 s
            chance, size = GAME[self.hist[self._at(k)][1]]["burst"]
            if _h(k, 9) < chance:
                inten = max(inten, size * (0.3 + 1.2 * _h(k, 10) ** 2) * max(0.0, 1 - (t - k) / 2.2))
        tens = 0.01
        for k in range(math.floor(t / 5.0) - 3, math.floor(t / 5.0) + 1):
            t_k = 5.0 * (k + _h(k, 11))
            if t_k <= t and _h(k, 12) < GAME[self.hist[self._at(t_k)][1]]["hit"]:
                tens = max(tens, 0.3 + 0.65 * _h(k, 13) - 0.06 * (t - t_k))
        near = max(1.3, G["near"][0] + G["near"][1] * _wander(t, 1.8, 14))
        params = {"foe_20": float(foe), "foe_10": float(round(foe * 0.35)),
                  "foe_40": float(max(foe, round(G["foe40"][0] + G["foe40"][1] * _wander(t, 5.0, 15)))),
                  "foe_nearest": round(near, 1), "eta_5": round(self._eta(t, st), 1),
                  "kills_5s": float(max(0, round(self._kills(t, i)))), "player_attack_intensity": round(inten, 1),
                  "tension": round(tens, 3), "boss_near": float(st == "boss"),
                  "mon_dist": round(16 + 9 * _wander(t, 6.0, 16), 1) if st == "boss" else 999.0}
        states = {"music_game_state": "mission", "music_combat": COMBAT[st], "music_objective": "None",
                  "minion_aggro_intensity": AGGRO[st], "player_state": "None"}
        return states, params

    def label(self, t: float) -> str:
        """The music state the recordings have for it: calm / fight / horde / boss ("build" is still calm there)."""
        st = self.hist[self._at(t)][1]
        return "calm" if st == "build" else st

    def step(self, now: float) -> None:
        self.states, self.params = self.at(now)

    def intent(self, now: float) -> Intent:
        mode, tier, energy = LEVEL[self.hist[self._at(now)][1]]
        return Intent(scene="mission", energy=energy, tension=0.0, urgent=tier == 3, dynamic=True, family="mission", mode=mode,
                      tier=tier, eta=self.params["eta_5"], crowd=self.params["foe_20"])


# ── the director ────────────────────────────────────────────────────────────────────────────────────────────────
# song parts a press goes to, best first (a boss: the net only offers peak parts then)
GOAL = {"calm": (("explore", "bridge"),), "build": (("build",), ("bridge", "explore")),
        "fight": (("skirmish", "horde"), ("peak",)), "horde": (("horde", "peak"), ("skirmish",)), "boss": (("horde", "peak"),)}
# parts the net's own moves may go to
LAND = {"calm": ("explore", "bridge", "build"), "build": ("explore", "bridge", "build"),
        "fight": ("skirmish", "horde", "peak"), "horde": ("skirmish", "horde", "peak"), "boss": None}
# parts the song may run on into by itself before something has to be done about it
NEAR = {"calm": ("explore", "bridge", "build"), "build": ("explore", "bridge", "build", "skirmish"),
        "fight": ("build", "skirmish", "horde", "peak"), "horde": ("build", "skirmish", "horde", "peak")}
SOON = 10.0                     # s: a press prefers moves that have landed by then, when the song has one
TRIES = 3                       # decisions without a playable answer before the StateDirector answers
DRIFT_S = 6.0                   # s in a part that doesn't fit the button
_MINE = {"_want", "_settled", "_off", "_ready", "_changing", "_warmed"}


class TableDirector(NetDirector):
    KEEP_SAY = True

    def __init__(self, lib, ratings=None, player=None):
        super().__init__(lib, ratings=ratings)
        self.gs, self.player = FakeGame(), player
        self._want = None                            # a press (or "next song") the music hasn't answered yet
        self._settled = "calm"                       # the last button it did answer
        self._off = None                             # since when the part playing hasn't fitted the button
        self._changing = False                       # the blend running now goes to another song
        self._ready = False
        self._warmed = None
        threading.Thread(target=self._prepare, daemon=True, name="net-prepare").start()

    def __setattr__(self, n, v):
        if n in _MINE:
            object.__setattr__(self, n, v)
        else:
            super().__setattr__(n, v)

    def _prepare(self):
        """The slow parts that need no GPU, before the first press: until they're done the StateDirector plays."""
        try:
            from .nn import conductor_net as CN, decisions, event_feats, gpu_render, gpu_routes as GR, selftrain, shadow, \
                song_prep, stem_room, thoughts  # noqa: F401
            CN._meta()
            GR.struct()
            self._ready = True
        except Exception:
            print("Conductor net unavailable, the state director plays:\n" + traceback.format_exc(limit=3), flush=True)
            self.errors = 3

    # ── what the page and the session see ──
    @property
    def state(self):
        return self.gs.state if self.net_active else self.inner.state

    @property
    def engine(self) -> str:
        """Who answers the next press: "net" or "director"."""
        waiting = self.errors < 3 and self.player is not None and self.player.now_playing() is None
        return "net" if self.net_active or waiting else "director"

    @property
    def say(self):
        return (self.said or {}).get("say") if self.net_active else None

    def skip(self) -> None:
        if self.net_active:
            self._want = {"skip": True, "tries": 0, "last": -1e9}
        else:
            self.inner.skip()

    def idle(self) -> None:
        """Paused for a while: the net leaves the GPU (it is loaded again by the next decision)."""
        self._release()

    def forget(self) -> None:
        """Its last cue was never played (paused just then, and something else was asked for since)."""
        self._busy_until, self._changing = 0.0, False

    def give_up(self) -> None:
        """Something broke outside the net's own error handling: the StateDirector plays from here on."""
        self.errors = 3
        if self.net_active:
            self._hand_back()

    # ── tick ──
    def tick(self, intent, now, position):
        st = getattr(self.inner, "forced_state", None) or "calm"
        if st != self.gs.state:
            self._press(st, now)
        self.gs.step(now)
        if self.errors >= 3:
            if self.net_active:
                self._hand_back()
            return self.inner.tick(intent, now, position)
        if self._was_mission and not self.net_active:         # the rows it needs can be made up: no 10 s wait
            self._t0 = now - 11.0 if self._ready else now
        if self.net_active and position is not None:
            from .nn import conductor_net as CN
            if self.rows and self.rows[-1]["key"] not in CN._meta():   # a song the net doesn't know is playing
                self._hand_back()
            else:
                self._warm_song()
                self._drift(now, position)
                if self._want is not None and self._hurry(now):
                    return self._inner_answer(intent, now, position)
        was = self.net_active
        cue = super().tick(intent, now, position)
        if cue is not None and not was and not self.net_active:
            self._want, self._settled = None, st              # the StateDirector answered it
        return cue

    def _inner_tick(self, intent, now, position):
        return None if self.net_active else self.inner.tick(intent, now, position)

    def _row(self, now, position):
        super()._row(now, position)
        self.rows[-1]["dir"] = self.gs.label(now)

    def _press(self, st, now):
        """The button as the game would have shown it: the last seconds of telemetry are rewritten with its onset."""
        from .moments import _presence
        from .states import state_of
        t0 = self.gs.press(st, now)
        for q in self.rows:
            if q["t"] >= t0:
                s, p = self.gs.at(q["t"])
                pr = _presence(s, p)
                q.update(game=state_of(self.gs.intent(q["t"])), dir=self.gs.label(q["t"]), p=pr, pe=pr, foe20=p["foe_20"],
                         eta5=p["eta_5"], kills=p["kills_5s"], inten=p["player_attack_intensity"], tens=p["tension"],
                         combat=s["music_combat"])
        self._want = None if st == self._settled else {"st": st, "up": RANK[st] > RANK[self._settled], "tries": 0, "last": -1e9}
        self._off = None

    def _hurry(self, now) -> bool:
        """A press is waiting: decide now. True = the net had its tries, the StateDirector should answer."""
        w = self._want
        if now < self._busy_until:
            if self._sched:                                   # a stem move: every channel back on the next bar
                if hasattr(self.player, "open_levels"):
                    self.player.open_levels()
                self._sched, self._busy_until = [], now
            elif self._changing:                              # never cut a song change short: it lands first
                return False
            else:
                self._busy_until = now
        if w["tries"] >= TRIES:
            return True
        if now - w["last"] >= 0.5:
            w["last"], self._last_dec = now, -1e9
        return False

    def _drift(self, now, position):
        """The song ran on into a part that doesn't fit the button (a drop under Calm): that has to change too."""
        st = self.gs.state
        if self._want is not None or st not in NEAR or now < self._busy_until or now - self._last_move < 8.0:
            self._off = None
            return
        if self._part(self.rows[-1]["key"] if self.rows else None, position) in NEAR[st]:
            self._off = None
        elif self._off is None:
            self._off = now
        elif now - self._off >= DRIFT_S:
            self._off = None
            self._want = {"st": st, "up": False, "tries": 0, "last": -1e9}

    def _warm_song(self):
        """The stems of the song playing, read before the first blend needs them."""
        tr = self.player.now_playing()
        if tr is not None and tr is not self._warmed:
            self._warmed = tr
            from . import routes
            threading.Thread(target=lambda: routes.warm(tr), daemon=True, name="warm-song").start()

    # ── the net's decision, with the button in it ──
    def _moment(self, now, position):
        m = super()._moment(now, position)
        if m is not None and self._want is not None and self._want.get("skip"):   # "next song" = this one has had its time
            from .nn import conductor_net as CN
            m["song_s"] = max(m["song_s"], CN._meta()[m["key"]]["len"] + 60.0)
        return m

    def _track(self, key):
        tr = super()._track(key)
        if tr is None:                                        # the playlist changed: the old song isn't in it
            cur = self.player.now_playing()
            tr = cur if cur is not None and self._key(cur) == key else None
        return tr

    def _decide(self, now, position, stems_only=False):
        if self._net is None:
            self._load()
        w = self._want
        cue = super()._decide(now, position, stems_only)
        if cue is not None:
            cur = self.player.now_playing()
            self._changing = cur is None or cue.track.path != cur.path
            self._off = None
            if w is not None and w is self._want:
                self._want = None
                if w.get("skip") and (self.said or {}).get("say"):
                    self.said["say"]["why"] = "You asked for another song."
            self._settled = self.gs.state
        elif w is not None and w is self._want and not stems_only:
            w["tries"] += 1
        return cue

    def _part(self, key, t) -> str | None:
        from .nn import gpu_routes as GR
        st = GR.struct().get(key)
        return GR.role_at(st, t) if st else None

    def _lands(self, c):
        """(part kind, where that part starts) a candidate arrives in; None = it stays where it is."""
        from .nn import gpu_routes as GR
        if c[0].endswith("stays)") or c[5] is None:
            return None
        seg = next((s for s in reversed(c[1]) if s["t1"] >= 1e3), None)
        st = GR.struct().get(seg["key"]) if seg else None
        if st is None:
            return None
        t = float(seg["at"]) + (float(c[4]) - float(seg["t0"])) * float(seg.get("rate", 1.0)) + 0.35   # bars and parts differ a little
        p = GR.part_at(st, t)
        return GR.role_at(st, t), (seg["key"], float(p[0]) if p else None)

    def _ask(self, m, cands):
        from .nn import conductor_net as CN, gpu_routes as GR
        st, w = self.gs.state, self._want
        to = [self._lands(c) for c in cands]
        change = np.array([c[6] in CN.SONG_CHANGE for c in cands])
        land = LAND[st]
        own = np.array([x is None or land is None or x[0] in land for x in to])
        if RANK[st] >= 2:                                     # loops are for calm and tension
            own &= np.array(["] loop -> " not in c[0] for c in cands])
        if w is None:
            return own, False
        p = m["pdec"]
        here = GR.part_at(GR.struct()[m["key"]], p) if m["key"] in GR.struct() else None
        if not w.get("skip") and not w["up"] and st != "boss" and here is not None:
            fits = NEAR[st] if st in ("fight", "horde") else GOAL[st][0]
            if self._part(m["key"], p) in fits and self._part(m["key"], p + 6.0) in fits:
                self._want, self._settled = None, st          # easing off, and the song is already there
                return own, False
        real = np.array([x is not None for x in to])
        if w.get("skip"):
            real &= change
        elif not CN.may_change(m):
            real &= ~change
        fresh = np.array([x is not None and (here is None or x[1] != (m["key"], float(here[0]))) for x in to])
        soon = np.array([c[4] - CN.DEC <= SOON for c in cands])
        tiers = [None] if st == "boss" else list(GOAL[st]) + ([None] if w.get("skip") else [])
        for new in (fresh, True):                             # the part playing now again only if there is nothing else
            for roles in tiers:
                k = real & new & np.array([x is not None and (roles is None or x[0] in roles) for x in to])
                if k.any():
                    q = k & soon
                    return (q if (q & ~change).any() or st == "boss" and q.any() else k), True
        return real & False, True

    # ── the StateDirector's turn ──
    def _rejoin(self):
        """It hasn't been asked since the net took over: what is playing, since when, and no old waits."""
        L = self.inner.legacy
        L.track, L.song_since = self.player.now_playing() or L.track, self._song[1]
        self.inner._busy_until = self.inner._hold_until = self.inner._hold_strong_until = 0.0
        self.inner._lead = None

    def _inner_answer(self, intent, now, position):
        w, self._want = self._want, None
        self._settled = self.gs.state
        self._rejoin()
        if w.get("skip"):
            self.inner.state = None                           # else a fight keeps its song, whatever was asked
            self.inner.skip()
        try:
            cue = self.inner.tick(intent, now, position)
        except Exception:
            print("state director:\n" + traceback.format_exc(limit=3), flush=True)
            return None
        if cue is None or cue.action != "play":
            return cue
        cur = self.player.now_playing()
        self._changing = cur is None or cue.track.path != cur.path
        beat = cue.track._period()
        if cur is not None and self._changing and (cue.route or {}).get("style", "punch") in ("punch", "echo", "game"):
            cue.route = {"style": "xfade2", "dur": 8 * beat + 0.05, "lead": False, "fallback": "blend"}   # songs always blend
            cue.style = "blend"
        self._last_move = now
        self._busy_until = now + cue.delay + float((cue.route or {}).get("dur") or 8 * beat) + 1.0
        return cue

    def _hand_back(self):
        w, self._want = self._want, None
        super()._hand_back()
        self._rejoin()
        if w is not None and w.get("skip"):
            self.inner.state = None
            self.inner.skip()

    def _release(self):
        had = self._net is not None
        super()._release()
        if had:
            try:
                from .nn import event_feats, gpu
                event_feats._BANK = None
                gpu.release()
            except Exception:
                pass


def make(lib, ratings, player):
    """The net's director when it can run here (net installed, a CUDA card, not switched off), else None."""
    try:
        from . import playlists
        from .app import net_on, net_switches
        if not net_on(playlists._load()):            # the game's own rule: the setting, the net, a card that can run it
            return None
        net_switches()                               # the rules the net was trained with: before anything of it is imported
        import conductor as _pkg
        _pkg.LIVE_APP = True
        import torch
        if not torch.cuda.is_available():
            return None
        return TableDirector(lib, ratings=ratings, player=player)
    except Exception as e:
        print("Conductor net unavailable, the state director plays:", e, flush=True)
        return None
