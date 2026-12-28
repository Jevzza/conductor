"""The Conductor net, live (plan M3 2026-12-10; the only player since 2026-12-20).

The Conductor net is the ONLY thing that picks music. Every 2 s it sees the last 10 s of the game (past only) and what
is playing, renders its candidate moves on the GPU and plays its best-scored move; its stem head rides the drums / bass /
melody levels. It plays every stretch the game reports as "mission" - the missions and the hub (the hub reports
"mission" too) - with whatever telemetry the game sends there.

What is not the net (user decisions 2026-12-20; nothing else is hard-coded):
  * the first seconds of a stretch, before the net has 10 s of game to read: if nothing is playing (app start, hub
    entry), and at the start of every mission, a calm part of a random library song (_calm_start)
  * a downvote: the downvoted song is masked out and the net must pick a song change from what is left (_ask), at every
    decision until it does. Before the net has taken over, the downvote starts a calm part of another random song.
  * the net fails (load or decision): it is released and restarted after RESTART_S (doubling, at most RESTART_MAX_S);
    meanwhile `down` is True and the app fades Conductor out so the game's own music plays (app.py).

The net's "director" state input (decisions._game) is state_label.StateLabel: the game's state with the hysteresis the
recordings' labels have. The net's moves become the live player's own Cues: jump points / own build-ups as seam jumps,
song changes with the live join styles (routes._join via cue.route), stem remixes and stem gains as layer / melody levels.
"""
from __future__ import annotations

import json
import os
import random
import collections
import time
import traceback

import numpy as np

from .cue import Cue
from .state_label import StateLabel

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# the songs played lately, kept across restarts. CONDUCTOR_NET_RECENT = another file (renders and tests: not the game's own)
_NET_RECENT = os.environ.get("CONDUCTOR_NET_RECENT") or os.path.join(HERE, "cache", "live", "net_recent.json")
LOG = os.path.join(HERE, "cache", "net_live.jsonl")
TRACE = os.environ.get("CONDUCTOR_TRACE")                # optional: every decision tick (watch page)
# 2026-12-18 user (mission end): the net plays on through the victory cutscene and the results screen - only with this
# switch AND a net trained with it (nn/mission_end.py; its .env.json sets the switch). Otherwise victory ends the stretch.
_mission_end = lambda: os.environ.get("CONDUCTOR_MISSION_END", "0") == "1"   # read when used: rollout sets it late
# 2026-12-19 training fix (plan B2-B6). Each is off unless its switch is set (a net trained with it carries the switch in
# its .env.json); off, nothing below changes what is offered, scored or played:
#   CONDUCTOR_STATE_IN / MUSIC_BACK / JUMP_BLEND   nn/state_in.py (read there, at import)
#   CONDUCTOR_AIRLOCK      the airlock / start-zone telemetry as net inputs (nn/airlock.py), for a net trained with them
#   CONDUCTOR_REST_NOCLIP  a "music out" move keeps its end point however long it is, and comes back as it was trained
#   CONDUCTOR_BACK_TEST    test only: "music back on the next bar" is played whenever it is on offer
#   CONDUCTOR_DIRECTOR_SEED  renders / tests: the dice of this director (unset: as always)
_airlock = lambda: os.environ.get("CONDUCTOR_AIRLOCK", "0") == "1"          # read when used, as the mission end
_rest_noclip = lambda: os.environ.get("CONDUCTOR_REST_NOCLIP", "0") == "1"
# 2026-12-19 training fix (plan C1): CONDUCTOR_MOVE_NOW=1 AND a net trained with the two-part target (its checkpoint says
# "go": 1; its .env.json sets the switch): the net's own "move now?" output decides whether anything is done at a
# decision, and its scores only say which move. Off, or any other net: the best-scored row decides, staying included, as before.
_move_now = lambda: os.environ.get("CONDUCTOR_MOVE_NOW", "0") == "1"       # read when used, as the mission end
RESTART_S, RESTART_MAX_S = 10.0, 120.0                   # a failed net is restarted after this long (doubling per failure)
WARM_S = 10.5                                            # s of game the net reads before its first decision of a stretch
NEW_MISSION_S = 30.0                                     # out of a mission longer than this: the next one is a new mission
LEAVE_TRIES = 10                                         # decisions with no way out of a downvoted song before it plays on
# 2026-12-20 (AMD / no card): the net runs on the graphics card (CUDA or ROCm) when it can, else on the processor - only
# when one decision there fits in this budget (decisions come every EVERY s and run inside the app's loop; a late move is
# put on the next bar by the player). Slower: Conductor stays off, as on a PC without a card.
CPU_BUDGET_S = float(os.environ.get("CONDUCTOR_CPU_BUDGET_S") or 1.0)
CALM_MIN_S = 6.0                                         # a calm start lands on a calm part at least this long, if the song has one


class CpuTooSlow(RuntimeError):
    """The net can't play on the processor here: one decision takes longer than CPU_BUDGET_S."""


class _Warming(Exception):
    """The net is being loaded (and timed) on the processor in the background: the music plays on meanwhile."""


class CardLost(Exception):
    """A replay's graphics card failed. The game goes on on the processor; a replay (training data, a score) must not:
    the net sits out while it reloads, and nothing in the file would say so."""


_CARD_WORDS = ("cuda", "hip", "cudnn", "miopen", "device", "kernel", "rocm", "hsa", "out of memory")


def card_error(exc: BaseException) -> bool:
    """Is this the graphics card / its driver failing (out of memory, a CUDA / ROCm error, a kernel it lacks), not a bug?"""
    try:
        import torch
        oom = getattr(torch.cuda, "OutOfMemoryError", None)
        if oom is not None and isinstance(exc, oom):
            return True
        acc = getattr(torch, "AcceleratorError", None)
        if acc is not None and isinstance(exc, acc):
            return True
    except Exception:
        pass
    return isinstance(exc, RuntimeError) and any(w in str(exc).lower() for w in _CARD_WORDS)


def cpu_line(why: str) -> str:
    """The game chat line when the net plays on the processor."""
    return f"Conductor: the music net runs on the processor (graphics card: {why})"


def _presence(gs):
    from .moments import _presence as P
    return P(gs.states, gs.params)


CALM_RUN_S = 60.0                                         # ...and stays calm at least this long, if any song's does (2026-12-23)
CALM_LEFT_S = 25.0                                        # a calm start leaves at least this much of the song to play
CALM_DB, CALM_SILENT_DB = -5.0, -30.0                    # ... this far under the song's loud level, and not (nearly) silence


def opens_calm(t, s) -> bool:
    """Does the calm part really sound calm from its first second? 2026-12-23 user: missions opened on intense music. A part
    called calm can begin on the loud tail of the part before it, or be the last seconds of the song dying away."""
    if (getattr(t, "duration", None) or t.segments[-1].end) - s.start < CALM_LEFT_S:
        return False
    r = np.asarray(getattr(t, "rms_db", None) if getattr(t, "rms_db", None) is not None else [], float)
    i = int(s.start)
    if len(r) < i + 4:
        return True                                      # its loudness isn't known: the part's own label decides
    r = r - np.percentile(r, 80)
    body = float(np.mean(r[i + 2:max(i + 4, int(min(s.end, s.start + 12)))]))
    return float(np.max(r[i:i + 3])) <= CALM_DB + 1.0 and CALM_SILENT_DB <= body <= CALM_DB


def calm_run(t, s) -> float:
    """Seconds of music from this part's start until the song turns loud (4 s in a row well over CALM_DB) or ends.
    2026-12-23 user: "a really sudden change inside of the hub" - the song's calm part was over after 30 s."""
    end = float(getattr(t, "duration", None) or t.segments[-1].end)
    r = np.asarray(getattr(t, "rms_db", None) if getattr(t, "rms_db", None) is not None else [], float)
    if len(r) < int(s.start) + 4:                        # its loudness isn't known: the parts' own labels decide
        from .song_roles import serves
        e = s.end
        for q in t.segments:
            if q.start >= e - 0.5 and serves(q, "calm"):
                e = q.end
        return e - s.start
    r = (r - np.percentile(r, 80))[int(s.start):]
    if len(r) < 4:
        return end - s.start
    loud = np.flatnonzero(np.convolve(r > CALM_DB + 3.0, np.ones(4), "valid") >= 4)
    return float(loud[0]) if len(loud) else end - s.start


def _known_key(tr):
    """The song's key, the one the net knows first. 2026-12-15: a playlist copy at a new path had spectrograms under its
    path key but its sections / net data under the title key, and `path or title` never got to the title: the net saw
    14 of 50 songs and played the same few."""
    from .nn import gpu_render as G, conductor_net as CN
    ks = [k for k in (G.key_for(tr.path), G.key_for(tr.title)) if k]
    meta = CN._meta()
    return next((k for k in ks if k in meta), ks[0] if ks else None)


class NetDirector:
    EVERY = 2.0
    KEEP_S = 40.0                                   # rows kept (the strip needs 10 s past)
    KEEP_SAY = False                                # standalone mode: what it's thinking, without a trace file (.said)

    def __init__(self, lib, ratings=None, downvotes=None):
        downvotes = downvotes if downvotes is not None else ratings       # `ratings=` kept as an alias
        self.lib = lib
        self.downvotes = downvotes
        self._leave = None                                     # {"key", "tries"}: a downvoted song is to be left now
        self._calm_next = None                                 # why a calm start is due at the next tick (None: not due)
        self._last_calm = -1e9
        self._label = StateLabel()                             # the net's "director" state input
        self.gs, self.player = None, None
        self.rows, self._sched = [], []
        self._stretch_of = None                                # loops.Stretch: how long the music has gone round one stretch
        self._net = None
        self._last_row = self._last_dec = self._last_move = -1e9
        self._last_accent = -1e9                               # the net's last layer / insert (nn/tiers.py)
        self._busy_until = 0.0
        self._blend = None                                     # the lead-in blend it started last (CUT_BLEND)
        self._song = (None, 0.0)
        self.errors, self._n = 0, 0
        self.down, self._down_until, self._fails = False, 0.0, 0   # the net failed: out until it is restarted
        # 2026-12-20: where the net runs. cpu_why: why it is on the processor (None: the graphics card); off: why it is off
        # for the rest of the session (the processor is too slow); notes: lines for the game chat (the app says each once)
        self.cpu_why, self.off, self.notes, self.cpu_ms = None, None, [], None
        self._warming, self._from_card = None, False           # the background load on the processor; moved there by a card failure
        self._key_track = None
        self._boss = False
        self._rode = self._room = None                         # the last stem ride / why it was held open (watch page)
        self.said = None                                       # the last decision (traced, or KEEP_SAY)
        self._misfit = None                                    # since when the song has had nothing for the fight
        self._recent = []                                      # song keys played, oldest first
        try:                                                   # 2026-12-15: kept across restarts (last 12 h)
            d_ = json.load(open(_NET_RECENT, encoding="utf-8"))
            ago = lambda w: time.time() - w
            self._recent = [k for k, w in d_.get("recent", []) if ago(w) < 12 * 3600]
            self._starts = [(time.monotonic() - ago(w), k) for w, k in d_.get("starts", []) if ago(w) < 3600]
        except Exception:
            pass
        self._rng = random.Random(0)
        self._pick_rng = random.Random()                       # the calm start's song (unseeded in the game)
        self.net_active = False
        self._was_mission = False                              # in a stretch the net plays (a mission or the hub)
        self._kind = None                                      # "mission" / "hub" / None
        self._t0 = None
        self._end = None                                       # mission_end.Live (MISSION_END only)
        # 2026-12-19: what it has playing and already did (nn/state_in.py). Bookkeeping only; kept when the net sees its
        # state (CONDUCTOR_STATE_IN) or a render asks for it (_keep_state / _moves_log)
        self._runs, self._accs, self._run = [], [], None       # its moves that run for a while; its hits; the level move on now
        self._keep_state = False                               # a render / rollout wants state_fields() with STATE_IN off
        self._moves_log = None                                 # a render: every move it made [{t, kind, name, until}]
        self._air = None                                       # airlock.Live (AIRLOCK only)
        self._mis0, self._left = None, -1e9                    # when this stretch began (for the state); when it last left one
        self._left_kind = None                                 # the kind of the stretch it last left
        self._land_next = None                                 # (switch time, cue) of the move it cued last (state label)
        s_ = os.environ.get("CONDUCTOR_DIRECTOR_SEED")
        if s_ not in (None, ""):
            self.reseed(int(s_))

    def reseed(self, s: int) -> None:
        """Renders and tests: this director's dice (its own and the calm start's)."""
        self._rng = random.Random(s)
        self._pick_rng = random.Random(s + 1)

    # ── what the app reads ──
    @property
    def state(self):
        """The music-state label (the net's "director" input): calm / build / fight / horde / boss, None outside."""
        return self._label.state

    @property
    def track(self):
        return self.player.now_playing() if self.player is not None else None

    def skip(self) -> None:
        """Another song now (a playlist switch): as a downvote's leave."""
        self.leave()

    # ── its own state (nn/state_in.py): bookkeeping, no decisions ─────────────────────────────────────────────
    def _tracking(self) -> bool:
        from .nn import state_in as SI
        return SI.ON or self._keep_state

    def state_fields(self, now: float) -> dict:
        """What it has playing and already did, as the moment fields the state inputs and the moves are built from
        (state_in.fields). A pure read."""
        from .nn import state_in as SI, conductor_net as CN
        hist = [(r["t"], r["lv"]) for r in self.rows if "lv" in r]
        return SI.fields(now, [t for t, _ in hist], [v for _, v in hist], self._runs, self._accs, self._busy_until,
                         self._last_move, self._last_accent, self._mis0, CN.DEC)

    def _note(self, c, now, kind, t0, t1, sched=None) -> None:
        """One move it just made: kept for its state (the kinds that run for a while; a hit) and for a render's report."""
        if self._tracking():
            self._runs = [r for r in self._runs if r[2] > now - 15.0]
            self._accs = [t for t in self._accs if t > now - 40.0]
            if kind in ("remix", "rest", "blend", "insert"):
                self._runs.append((kind, float(t0), float(t1), sched))
            if kind in ("layer", "insert"):
                self._accs.append(float(now))
            if kind in ("remix", "rest"):
                self._run = self._runs[-1]
        if self._moves_log is not None:
            self._moves_log.append({"t": float(now), "kind": {"rest": "music out", "back": "music back"}.get(kind, kind),
                                    "name": c[0], "at": float(t0), "until": float(t1)})

    # ── the game, as the recordings have it (moments.replay rows) ─────────────────────────────────────────────
    def _row(self, now, position):
        gs = self.gs
        g = gs.params.get
        tr = self.player.now_playing() if self.player is not None else None
        from .song_roles import state_of
        it = gs.intent(now)
        self.rows.append({"t": now, "game": state_of(it), "dir": self.state, "track": tr, "pos": position,
                          "key": self._key(tr), "p": _presence(gs), "pe": _presence(gs),
                          "foe20": float(g("foe_20", 0) or 0), "eta5": float(g("eta_5", 99) or 99),
                          "kills": float(g("kills_5s", 0) or 0), "inten": float(g("player_attack_intensity", 0) or 0),
                          "tens": float(g("tension", 0) or 0), "combat": gs.states.get("music_combat"),
                          "obj": gs.states.get("music_objective"), "rest": False})
        from .nn import loops as LP
        if LP.STUCK:                                       # 2026-12-22 (CONDUCTOR_STUCK_DUE)
            if self._stretch_of is None:
                self._stretch_of = LP.Stretch()
            self.rows[-1]["stretch"] = self._stretch_of.add(now, self.rows[-1]["key"], position)
        if self._tracking():                               # drums / bass / melody as the player has them (its state)
            self.rows[-1]["lv"] = self._levels_now()
        while self.rows and self.rows[0]["t"] < now - self.KEEP_S:
            self.rows.pop(0)

    def _key(self, tr):
        if tr is None:
            return None
        return _known_key(tr)

    def _keys(self):
        """{song key: Track} of the library playing now (rebuilt when the playlist changes)."""
        lib = self.lib
        from .nn import song_prep
        st = song_prep.stamp()                                 # songs processed since: some have their own data now
        if self._key_track is None or self._key_track[0] is not lib or self._key_track[2] != st:
            mp = {}
            for t in lib.tracks:
                k = _known_key(t)
                if k:
                    mp.setdefault(k, t)
            self._key_track = (lib, mp, st)
        return self._key_track[1]

    def _track(self, key):
        t = self._keys().get(key)
        if t is None and key is not None:                  # 2026-12-20: after a playlist switch the song still playing is
            np_ = self.track                               # in the old list only - every move off it was dropped
            if np_ is not None and _known_key(np_) == key:
                t = np_
        return t

    def _end_net(self) -> bool:
        """The net in charge was trained on the mission end (MISSION_END): it plays on through victory + results."""
        return _mission_end() and self.net_active and self._net is not None and getattr(self._net[0], "end_", 0) > 0

    def plays_end(self) -> bool:
        """app.py: victory is no cutscene while this is true (the net plays through it)."""
        return self._end_net()

    def _stretch(self):
        """The stretch the game is in: "mission", "hub" (the hub reports music_game_state "mission" too) - both played
        by the net - or None (menus, loading screens, cutscenes: the song playing plays on)."""
        gs = self.gs
        if gs is None:
            return None
        if self._end is not None and self._end_net() and self._end.through(gs.states.get("music_game_state")):
            return "mission"                               # the victory cutscene / results screen of the mission it plays
        if gs.states.get("music_game_state") != "mission":
            return None
        return "hub" if gs.states.get("music_zone") == "hub" else "mission"

    def _in_mission(self):
        return self._stretch() is not None

    # ── hooks for standalone mode (standalone_net.py overrides _inner_tick) ──
    def _inner_tick(self, intent, now, position):
        """The net is not deciding (yet): a calm start when one is due or nothing is playing; else nothing."""
        return self._calm_tick(now, position)

    soft = None                                            # reflex.Reflex, when moment accents are on
    sight = None                                           # nn/foresee.Sight, when the net has foresight

    # ── the calm start: a calm part of a random library song (user 2026-12-20) ───────────────────────────────
    def _calm_tick(self, now, position):
        if self.player is None or self.lib is None:
            return None
        why = self._calm_next
        if why is None and self.player.now_playing() is None:
            why = "nothing playing"
        if why is None or now - self._last_calm < 5.0:
            return None
        cue = self._calm_start(now, position, why)
        if cue is None and self._calm_next is not None:      # nothing to start from: the net takes over what plays
            print(f"♪ calm start ({why}): no song to start - the net goes on with what plays", flush=True)
            self._last_calm = now
        self._calm_next = None
        return cue

    def _calm_start(self, now, position, why):
        """A calm part of a random library song (never the playing one, never a downvoted one; songs the net knows and
        hasn't played lately first). From silence it fades in; over a song it is a 2-bar blend on a bar line."""
        from .song_roles import serves
        cur = self.player.now_playing() if self.player is not None else None
        dv = self.downvotes
        pool = [t for t in self.lib.tracks if (cur is None or t.path != cur.path) and not (dv is not None and dv.has(t))]
        if self._stretch() == "hub":                       # 2026-12-20 user: only calm songs in the hub
            pool = [t for t in pool if self._calm_song(t)] or sorted(pool, key=self._calm_s, reverse=True)[:1]
        if not pool:                                       # no other song: a calm part of the one playing, if it has one
            if cur is None or position is None:
                return None
            pool = [cur]
        opens = lambda t: [s for s in getattr(t, "segments", []) if serves(s, "calm") and s.end - s.start >= CALM_MIN_S and opens_calm(t, s)]
        runs = {t.path: [(calm_run(t, s), s) for s in opens(t)] for t in pool}
        need = min(CALM_RUN_S, 0.8 * max([r for v in runs.values() for r, _ in v] or [0.0]))   # or close to the longest there is
        long_ = lambda t: [s for r, s in runs.get(t.path, []) if r >= need]
        pool = [t for t in pool if long_(t)] or [t for t in pool if opens(t)] or pool   # songs with a part that opens calm (and stays so)
        try:
            from .nn import conductor_net as CN
            meta, keys = CN._meta(), {t.path: _known_key(t) for t in pool}
            known = [t for t in pool if keys[t.path] in meta]
            pool = known or pool
            fresh = [t for t in pool if keys.get(t.path) not in self._recent[-10:]]
            pool = fresh or pool
        except Exception:
            pass                                           # the net's song data can't be read: any song
        t = self._pick_rng.choice(pool)
        calm = long_(t) or opens(t) or [s for s in getattr(t, "segments", []) if serves(s, "calm")]
        if t is cur and not calm:
            return None                                    # the only song has no calm part: nothing to start
        calm = [s for s in calm if s.end - s.start >= CALM_MIN_S] or calm
        start = float(self._pick_rng.choice(calm).start) if calm else 0.0
        beat = t._period()
        if cur is None or position is None:
            cue = Cue(t, start, 2.0, 0.0, "start:calm", style="blend")
        else:
            at = float(cur.next_bar(position + 1.6))
            cue = Cue(t, start, 4.0, max(0.0, at - position), "start:calm", at=at, style="blend",
                      route={"style": "xfade2", "dur": 8 * beat + 0.05, "lead": False, "fallback": "blend"})
        self._last_calm = now
        self._busy_until = max(self._busy_until, now + cue.delay + 8 * beat + 1.0)
        if why == "downvote":
            cue.forced = "downvote"                        # the change log tags it (marks / reward tools leave it out)
        print(f"♪ calm start ({why}): {t.title} @ {start:.0f}s", flush=True)
        return cue

    def _landing(self, c, m):
        """(track, song time) where this candidate lands; None = it stays where it is."""
        segs, ct, kb, label = c[1], c[4], c[5], c[6]
        n = len(m["pre"])
        if label in ("keep", "stem remix"):
            return None
        if label == "jump point" and "[" in c[0]:          # a jump built as a blend (JUMP_BLEND): where its new part is at ct
            s = next((s for s in reversed(segs[n:]) if s["key"] == m["key"] and s["t1"] >= 1e3), None)
            return None if s is None else (self._track(m["key"]), float(s["at"]) + (float(ct) - float(s["t0"])) * float(s.get("rate", 1.0)))
        if label in ("jump point", "own build/bridge") or (kb == m["key"] and not label.startswith("in-song ")):
            s = next((s for s in segs[n + 1:] if s["key"] == m["key"]), None)
            return None if s is None else (self._track(m["key"]), float(s["at"]))
        s = next((s for s in reversed(segs[n:]) if s["key"] == kb and s["t1"] >= 1e3), None)
        return None if s is None else (self._track(kb), float(s["at"]) + (float(ct) - float(s["t0"])) * float(s.get("rate", 1.0)))

    def _kinds(self, cands, m):
        from .sections import kind
        out = []
        for c in cands:
            l = self._landing(c, m)
            out.append(None if l is None or l[0] is None else kind(l[0], l[1] + 0.3))
        return np.array(out, object)

    # 2026-12-20 user: "always calm in the hub, play only calm songs" (the net was never trained on the hub)
    HUB_CALM_SHARE = 0.5                                     # a calm song: at least this share of it is calm parts (2026-12-23 user: half is enough, those parts loop)

    @staticmethod
    def _calm_s(t) -> float:
        """The share of a song that is calm parts."""
        from .song_roles import serves
        segs = getattr(t, "segments", None) or []
        tot = sum(s.end - s.start for s in segs)
        return sum(s.end - s.start for s in segs if serves(s, "calm")) / tot if tot > 0 else 0.0

    def _calm_song(self, t) -> bool:
        """A song for the hub. 2026-12-23 user: few calm songs = the same ones again; none = the one with the calmest parts."""
        if self._calm_s(t) >= self.HUB_CALM_SHARE:
            return True
        dv = getattr(self, "downvotes", None)
        lib = [x for x in getattr(getattr(self, "lib", None), "tracks", None) or [] if not (dv is not None and dv.has(x))]
        if not lib or any(self._calm_s(x) >= self.HUB_CALM_SHARE for x in lib):
            return False
        best = max(lib, key=self._calm_s)
        return self._calm_s(best) > 0 and best.path == t.path

    def _hub_calm(self, m) -> bool:
        """The hub with nobody near (nn/feedback.hub_calm: the same test the training uses)."""
        zone = self._stretch() == "hub"
        if not zone:
            return False
        try:
            from .nn.feedback import hub_calm
        except ImportError:                                # a tree without it: the same test, here (keep in step)
            try:
                from .nn.decisions import TICK
                g, d = m["game"], int(10.0 / TICK)
                w = g[max(0, d - int(10.0 / TICK)):d + 1]
                return not len(w) or bool(float(w[:, 10].max()) * 30.0 <= 3.0 and not ((w[:, 3] > 0.5) | (w[:, 8] > 0.5)).any())
            except Exception:
                return True
        try:
            return bool(hub_calm(m, zone=True))
        except Exception:
            return True

    def _hub_ok(self, c, m) -> bool:
        """In the hub: is this move's song a calm song? (2026-12-20 user: restrict the song pool; parts are the net's call)"""
        last = c[1][-1] if c[1] else {}
        t = self._track(last.get("key") or m["key"])
        return t is not None and self._calm_song(t)

    def _ask(self, m, cands):
        """(which candidates are on offer, whether one of them must be played now); None = all of them."""
        if getattr(self, "_leave", None) is None and self._hub_calm(m):   # the hub, nobody near (a Psykhanium fight is no hub)
            hub = np.array([self._hub_ok(c, m) for c in cands])
            if hub.all():
                return None, False
            if not hub.any():
                return None, False                          # nothing calm to go to: it plays on (logged once by the caller)
            return hub, not hub[0]                         # a crowd song playing (back from a mission): move to a calm song
        if getattr(self, "_leave", None) is None:              # stubs in the parity tests have no _leave
            return None, False
        # leaving a downvoted song: only song changes, to songs that are not downvoted, never a cut (always a blend)
        from .nn import conductor_net as CN
        dv = self.downvotes
        def ok(c):
            if c[6] not in CN.SONG_CHANGE or "[cut]" in c[0] or c[5] == m["key"]:
                return False
            t = self._track(c[5])
            return t is not None and not (dv is not None and dv.has(t))
        mask = np.array([ok(c) for c in cands])
        if not mask.any():
            self._leave["tries"] += 1
            if self._leave["tries"] >= LEAVE_TRIES:
                print(f"♪ Conductor net: no way out of the downvoted song in {LEAVE_TRIES} tries - it plays on", flush=True)
                self._leave = None
                return None, False
        return mask, True

    # ── leaving a downvoted song (app.py: a downvote) ─────────────────────────────────────────────────────────
    def leave(self):
        """Leave the playing song now, as a blend. In charge, the net must pick a song change to a song that is not
        downvoted: pending, asked at every decision (0.5 s apart for the first 3, then every 2 s) until the playing song
        differs. Before the net is in charge: a calm part of another random song."""
        if self.net_active:
            self._leave = {"key": self._song[0], "tries": 0}
        else:
            self._calm_next = "downvote"

    def _leave_cadence(self):
        return 0.5 if getattr(self, "_leave", None) is not None and self._leave["tries"] < 3 else self.EVERY

    # ── tick ───────────────────────────────────────────────────────────────────────────────────────────────
    def tick(self, intent, now, position):
        lt = self._land_next
        if lt is not None and now >= lt[0]:                # the last move is heard: its part holds the label (state_label.py)
            self._land_next = None
            self._label_land(*lt)
        self._label.update(intent, now, playing=position is not None)      # the net's "director" state input
        cue = self._tick(intent, now, position)
        if cue is not None and cue.action == "play":       # a move is cued: the label waits until it is heard
            t_sw = now + float(cue.delay or 0.0)
            self._label.busy(t_sw + 0.2)
            self._land_next = (t_sw, cue)
        return cue

    def _label_land(self, t_sw, cue):
        try:
            from .routes import LAYER_STYLES
            from .song_roles import role_of
            seg = cue.track.segment_at(float(cue.start) + 0.05)
            r = cue.route or {}
            lay = t_sw + float(r.get("dur") or 0.0) if (r.get("layered") or r.get("style") in LAYER_STYLES) else None
            self._label.land(t_sw, role_of(seg), float(cue.start), float(seg.end), float(cue.track._period()),
                             lead_drop=getattr(cue, "lead_drop", None), layered_until=lay)
        except Exception:
            pass                                           # a stub track (tests) or no sections: no dwell

    def _tick(self, intent, now, position):
        if _mission_end() and self.gs is not None:           # 2026-12-18: when victory / the results screen came (net input)
            if self._end is None:
                from .nn.mission_end import Live
                self._end = Live()
            self._end.see(self.gs.states.get("music_game_state"), now, self._end_net())
        if self.down:                                      # the net failed: out until it is restarted (the game's music plays)
            if now < self._down_until:
                return None
            self.down = False                              # loaded again by the take-over below, inside a stretch only
            self.rows.clear()
            self._t0 = now                                 # it reads WARM_S of game again first
            print("♪ Conductor net: back - it takes over again once it has read the game", flush=True)
        kind = self._stretch() if self.player is not None else None
        if _airlock() and self.gs is not None and kind is not None:   # 2026-12-19: gates / the start zone (net input)
            if self._air is None:
                from .nn.airlock import Live as AirLive
                self._air = AirLive()
            self._air.see(self.gs.params, now)
        if kind != self._kind and self._was_mission:      # the stretch ended (or became another): the net steps out
            if self.net_active:
                self._hand_back()
            self._left = now                              # when it left (a short gap is not a new mission)
            self._left_kind = self._kind
            self._was_mission = False
            self.rows.clear()
            if self._end is not None:
                self._end.reset()
            if self._air is not None:
                self._air.reset()
        self._kind = kind
        if kind is None:
            return self._inner_tick(intent, now, position)
        if not self._was_mission:                         # a stretch begins
            new = (self._mis0 is None or now - self._left > NEW_MISSION_S or now < self._mis0
                   or self._left_kind not in (None, kind))  # hub -> mission (or back): a new stretch, however quick
            if new:                                       # (a short interruption is not a new mission)
                self._mis0 = now
                if kind == "mission":
                    self._calm_next = "mission start"     # user 2026-12-20: every mission opens on a calm random song part
            self._was_mission, self._t0 = True, now
            if self._end is not None:
                self._end.reset()
        if now - self._last_row >= 0.2 - 1e-6:
            self._last_row = now
            self._row(now, position)
        boss = intent == "boss" or self.gs.states.get("music_combat") == "boss"
        self._boss = boss
        self._apply_sched(now)
        if self._calm_next is not None or position is None:   # a calm start is due, or nothing is playing
            if self.net_active and self._leave is not None and self._calm_next is None:
                self._leave = None                           # the song it was to leave is gone
            return self._inner_tick(intent, now, position)
        # the net takes over once it has WARM_S of game and a song it knows is playing
        if not self.net_active:
            if now - self._t0 < WARM_S or self.rows[-1]["key"] is None:
                return self._inner_tick(intent, now, position)
            from .nn import conductor_net as CN
            if self.rows[-1]["key"] not in CN._meta():     # known by name only (too short, or still being processed): the net
                return self._inner_tick(intent, now, position)   # has nothing to move; it plays on to its end
            try:
                self._load()
            except _Warming:                               # loading on the processor in the background: the song plays on
                return self._inner_tick(intent, now, position)
            except CpuTooSlow as e_:
                self._too_slow(str(e_), now)
                return None
            except Exception:
                self._fail("load", now)
                return None
            self.net_active = True
            self._song = (self.rows[-1]["key"], now)
            print(f"♪ Conductor net: in charge of the music ({kind})", flush=True)
        # 2026-12-14 event tiers: a game moment is answered at once, not at the next 2 s tick
        fresh = getattr(self._net[0], "tiers", False) and self.soft is not None and bool(self.soft.m.hist) and \
            self.soft.m.hist[-1][0] > self._last_dec and now - self._last_dec >= 0.3
        if now - self._last_dec < self._leave_cadence() and not fresh:
            return None
        self._last_dec = now
        if self._leave is not None and self._leave["key"] != self._song[0]:
            self._leave = None                                 # the playing song differs: done
        try:
            # 2026-12-11 (G2): while a move is pending or blending, keep riding the stems - only new moves wait
            cue = self._decide(now, position, stems_only=now < self._busy_until)
        except _Warming:                                   # (standalone mode loads the net inside its decision)
            return None
        except CpuTooSlow as e_:
            self._too_slow(str(e_), now)
            return None
        except Exception as e_:
            if not self._gpu_failed("decide", e_):         # on the graphics card: the next decision runs on the processor
                self._fail("decide", now)
            return None
        self._fails = 0
        return cue

    def _fail(self, where, now=None):
        """The net failed: released, and restarted after RESTART_S (doubling per failure in a row, at most RESTART_MAX_S).
        Meanwhile `down` is True: the app fades Conductor out and the game's own music plays."""
        now = time.monotonic() if now is None else now
        self.errors += 1
        self._fails += 1
        wait = min(RESTART_MAX_S, RESTART_S * 2 ** (self._fails - 1))
        print(f"Conductor net {where} failed ({self.errors} so far) - the game's music plays, restart in {wait:.0f} s:\n"
              + traceback.format_exc(limit=3), flush=True)
        if self.net_active:
            self._hand_back()
        else:
            self._release()
        self.down, self._down_until = True, now + wait

    def _hand_back(self):
        """The net steps out (its stretch ended, or it failed): the stems go back to full, the GPU is freed. A leave still
        pending becomes a calm start (the downvoted song is still left)."""
        self.net_active = False
        self._sched = []
        self._blend = None
        self._ride = None
        self._runs, self._accs, self._run = [], [], None
        try:
            if hasattr(self.player, "schedule_levels"):     # a half-played stem move must not mute after the hand-back
                with self.player._lock:
                    self.player._levels = None
            if hasattr(self.player, "set_melody"):
                self.player.set_melody(1.0, 1.0)
                self.player.set_layer(1.0, 1.0)
            if hasattr(self.player, "set_drums"):
                self.player.set_drums(1.0, 1.0)
        except Exception:
            pass
        self._release()
        if getattr(self, "_leave", None) is not None:
            self._leave = None
            self._calm_next = "downvote"
        print("♪ Conductor net: out of this stretch", flush=True)

    def _release(self):
        """The net out of memory (GPU caches handed back; nothing stays resident while idle)."""
        if self._net is None:
            return
        self._net = None
        try:
            from .nn.gpu import release
            release()
        except Exception:
            pass

    def _load(self, sync: bool = False):
        """The net on the live device (nn/gpu.device: the graphics card, else the processor). On the processor it is
        loaded and one dry decision timed in a background thread (_Warming until it is ready; sync=True: here, for the
        app's start); CpuTooSlow when that decision is over CPU_BUDGET_S. A card that fails (card_error) hands the
        session to the processor."""
        if self._net is not None:
            return
        from .nn import gpu as GPU
        w = self._warming
        if w is not None:                                  # the background load
            if w["thread"].is_alive():
                raise _Warming()
            self._warming = None
            if w.get("err") is not None:
                raise w["err"]
            self._net = w["net"]
            if w.get("ms") is not None:
                self.cpu_ms = w["ms"]
        else:
            if GPU.device().type == "cpu" and self.cpu_ms is not None and self.cpu_ms > CPU_BUDGET_S * 1000:
                raise CpuTooSlow(f"{self.cpu_why}; the processor takes {self.cpu_ms} ms a decision, the net needs under "
                                 f"{CPU_BUDGET_S * 1000:.0f} ms")
            if GPU.device().type == "cpu" and not sync:
                self._warm_cpu()
                raise _Warming()
            try:
                self._net = self._load_on(GPU.device())
            except Exception as e_:
                if not self._gpu_failed("load", e_):
                    raise
                raise _Warming()                           # (_gpu_failed started the processor's load)
            if GPU.device().type == "cpu" and self.cpu_ms is None:
                s_ = self.dry_decision()
                if s_ is not None:
                    self.cpu_ms = round(s_ * 1000)
        if GPU.device().type == "cpu":
            if self.cpu_why is None:                       # (CONDUCTOR_NET=1 / "net_director": true without a usable card)
                self.cpu_why = "none PyTorch can use"
                self._note_line(cpu_line(self.cpu_why))
            if self.cpu_ms is not None:
                print(f"♪ Conductor net: one decision on the processor takes {self.cpu_ms} ms "
                      f"(budget {CPU_BUDGET_S * 1000:.0f} ms)", flush=True)
            if self.cpu_ms is not None and self.cpu_ms > CPU_BUDGET_S * 1000:
                self._release()
                raise CpuTooSlow(f"{self.cpu_why}; the processor takes {self.cpu_ms} ms a decision, the net needs under "
                                 f"{CPU_BUDGET_S * 1000:.0f} ms")
        if getattr(self._net[0], "tiers", False) and self.soft is not None:
            self.soft.rules = False                        # 2026-12-14: the net plays the layers itself, no hand-written ones

    def _warm_cpu(self) -> None:
        """Load the net on the processor and time one dry decision, off the app's loop (the music plays on)."""
        import threading
        w = {"net": None, "ms": None, "err": None}

        def work():
            try:
                import torch
                net = self._load_on(torch.device("cpu"))
                s_ = self.dry_decision(net=net)
                w["net"], w["ms"] = net, (round(s_ * 1000) if s_ is not None else None)
            except Exception as e_:
                print("Conductor net: loading on the processor failed:\n" + traceback.format_exc(), flush=True)
                w["err"] = e_
        w["thread"] = threading.Thread(target=work, daemon=True, name="conductor-net-cpu")
        self._warming = w
        w["thread"].start()

    def _load_on(self, dev):
        import torch
        from .nn import shadow as SH, selftrain as ST
        from .nn.decisions import TMAX, TICK
        from .nn import conductor_net as CN
        net, mu, sd, theta, cooldown = SH._load_net(dev)
        if net.ne_ > CN.NE_BASE:
            from . import sections
            sections.load()
        past = torch.ones(TMAX, mu.shape[0], device=dev)
        past[int(CN.DEC / TICK) + 1:, :18] = 0.0
        cal = torch.tensor(ST._calib()).to(dev)
        return (net, mu, sd, theta, cooldown, past, cal)

    # ── where it runs (2026-12-20: AMD cards, PCs without a card) ────────────────────────────────────────────────────
    def _note_line(self, text: str) -> None:
        print("♪ " + text, flush=True)
        self.notes.append(text)

    def start_on_cpu(self, why: str) -> None:
        """The app found no graphics card the net can use (why): the net plays on the processor this session."""
        from .nn import gpu as GPU
        GPU.use("cpu")
        self.cpu_why = why
        self._note_line(cpu_line(why))

    def preflight(self) -> str | None:
        """On the processor, before anything plays: the net loaded and one dry decision timed (then released again).
        None when it can play (or no song the net knows is there yet: timed at its first load), else why it can't."""
        try:
            self._load(sync=True)
        except CpuTooSlow as e_:
            return str(e_)
        finally:
            self._release()
        return None

    card_only = False                                      # True in replays (snippet): a card failure stops them

    def _gpu_failed(self, where: str, exc: BaseException) -> bool:
        """The graphics card failed (card_error: driver / ROCm error, out of memory, a kernel it lacks): this session goes
        on on the processor, loaded in the background. True when it moved; False (the usual restart on the card): not a
        card error, already on the processor, or the processor is known to be too slow."""
        from .nn import gpu as GPU
        if isinstance(exc, CardLost):
            raise exc
        if GPU.device().type != "cuda" or not card_error(exc):
            return False
        if self.card_only:
            import torch
            try:
                free, total = (x // 2 ** 20 for x in torch.cuda.mem_get_info())
                mem = (f"card {free} of {total} MB free, this process holds {torch.cuda.memory_reserved() // 2 ** 20} MB "
                       f"(peak {torch.cuda.max_memory_reserved() // 2 ** 20})")
            except Exception:
                mem = "card memory unknown"
            raise CardLost(f"{where}: {type(exc).__name__}: {str(exc)[:600]} | {mem}") from exc
        if self.cpu_ms is not None and self.cpu_ms > CPU_BUDGET_S * 1000:
            return False
        print(f"Conductor net {where} failed on the graphics card - the net goes on on the processor:\n"
              + "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)), flush=True)
        if self.net_active:
            self._hand_back()
        else:
            self._release()
        GPU.use("cpu")
        self._from_card = True
        self.cpu_why = f"it failed ({type(exc).__name__}: {str(exc).splitlines()[0][:80] if str(exc) else where})"
        self._note_line(cpu_line(self.cpu_why))
        self._warm_cpu()
        return True

    def _too_slow(self, why: str, now: float) -> None:
        """The processor is too slow. Moved there by a card failure: back to the card, restarted as after any failure
        (game music meanwhile). Without a usable card: off for the session."""
        if not self._from_card:
            self._go_off(why)
            return
        from .nn import gpu as GPU
        GPU.use("cuda")
        self._from_card, self.cpu_why = False, None
        print(f"♪ Conductor net: the processor is too slow ({why}) - back to the graphics card", flush=True)
        self._fail("load", now)

    def _go_off(self, why: str) -> None:
        """The processor is too slow: the net is off for the rest of the session and the game's own music plays."""
        if self.net_active:
            self._hand_back()
        else:
            self._release()
        self.off = why
        self.down, self._down_until = True, float("inf")
        from .app import off_message
        self._note_line(off_message(why))

    def dry_decision(self, key: str | None = None, net=None) -> float | None:
        """Seconds one decision's scoring takes (its candidate moves rendered and scored by the net, warm: the second of
        two), on a quiet stretch of a library song. Runs on a copy of this director (safe beside the app's loop):
        nothing is played or kept. net: a loaded net (_load_on) to time; else this director's, or one loaded for it.
        None: no song the net knows."""
        import copy
        import random as _r
        from .nn import conductor_net as CN, gpu as GPU
        from .moments import STEP, PRE_S
        meta = CN._meta()
        keys = [k for k in self._keys() if k in meta]
        key = key or (keys[0] if keys else None)
        if key is None or key not in meta:
            return None
        own = net is None and self._net is None
        probe = copy.copy(self)
        probe._net = net or self._net or probe._load_on(GPU.device())
        probe.sight = probe._end = probe._air = None       # (their inputs read as zeros: nothing shared with the loop)
        pos0 = max(0.0, min(60.0, float(meta[key]["len"]) / 3))
        probe.rows = [{"t": j * STEP, "game": "calm", "dir": None, "track": None, "pos": pos0 + j * STEP, "key": key,
                       "p": 1.0, "pe": 1.0, "foe20": 0.0, "eta5": 99.0, "kills": 0.0, "inten": 0.0, "tens": 0.0,
                       "combat": None, "obj": None, "rest": False} for j in range(int(PRE_S / STEP) + 1)]
        now = probe.rows[-1]["t"]
        probe._song, probe._rng = (key, 0.0), _r.Random(0)
        took = None
        try:
            for _ in range(2):                             # the first one also reads the songs from disk
                t0 = time.perf_counter()
                m = probe._moment(now, probe.rows[-1]["pos"])
                if m is None:
                    return None
                m.update(since_move=1e9, since_accent=1e9, mo=[], blend=None, plays=collections.Counter())
                from .nn import state_in as SI
                if SI.ON:                                  # (as _decide: a net trained with its own state sees it)
                    m.update({k_: v_ for k_, v_ in probe.state_fields(now).items() if k_ not in ("since_move", "since_accent")})
                probe._score(m, CN.candidates_x(m, 5, probe._rng, pool=keys or [key]), now)
                took = time.perf_counter() - t0
            return took
        finally:
            if own:
                probe._net = None
                GPU.release()

    def _moment(self, now, position):
        from .nn import conductor_net as CN
        from .nn.decisions import TMAX, _game
        from .moments import _strip, PRE_S, POST_S, STEP
        meta = CN._meta()
        rows = list(self.rows)
        a, b = int(PRE_S / STEP), int(POST_S / STEP)
        if len(rows) < a + 1:
            rows = [rows[0]] * (a + 1 - len(rows)) + rows
        i = len(rows) - 1
        rows = rows + [dict(rows[-1], t=rows[-1]["t"] + STEP * (k + 1)) for k in range(b + 1)]   # future: masked
        t0 = rows[i]["t"] - PRE_S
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
        if not segs or segs[-1]["key"] != rows[i]["key"]:
            return None
        cur = segs[-1]
        strip = _strip(rows, i, [])
        if cur["key"] != self._song[0]:
            self._song = (cur["key"], now)
        return {"game": _game(strip, TMAX), "T": min(TMAX, len(strip["t"])), "key": cur["key"],
                "pre": [dict(s) for s in segs[:-1]], "cur": {"key": cur["key"], "t0": cur["t0"], "at": cur["at"]},
                "pdec": cur["at"] + (CN.DEC - cur["t0"]), "song_s": now - self._song[1], "src": "live", "rid": 0,
                "boss": rows[i]["combat"] == "boss"}

    def _decide(self, now, position, stems_only=False):
        import torch
        from .nn import conductor_net as CN, gpu_render as G, gpu_routes as GR
        from .nn.decisions import TMAX, TICK, _action
        net, mu, sd, theta, cooldown, past, cal = self._net
        m = self._moment(now, position)
        if m is None:
            return None
        m["since_move"] = now - self._last_move
        m["stretch_s"] = float(self.rows[-1].get("stretch", 0.0)) if self.rows else 0.0
        m["hub"] = self._hub_calm(m)                       # 2026-12-20: the "in the hub" input (nets trained with HUB_TRAIN)
        if CN.TRACK_BLEND:                                 # is one of its blends still playing? (the "land now" move)
            m["blend"] = self._blend_now(m, now)
        if getattr(net, "tiers", False):                   # the moments of the last seconds and its last layer / insert
            from .nn import tiers as TI
            m["mo"] = TI.live(self.soft.m.hist, now) if self.soft is not None else []
            m["since_accent"] = now - self._last_accent
        meta = CN._meta()
        keys = list(self._keys())                              # only songs in the playlist
        dv = self.downvotes
        if dv is not None:                                     # downvoted songs are never offered (the playing one stays resolvable)
            keys = [k for k in keys if k == m["key"] or not dv.has(self._track(k))]
            if not [k for k in keys if k != m["key"]] and self._leave is not None:   # nothing else left to change to
                print("♪ Conductor net: no other song left after downvotes - it plays on", flush=True)
                self._leave = None
        if m["hub"] and getattr(self, "_leave", None) is None:   # in the hub only its songs are drawn, also when none is
            calm = [k for k in keys if self._calm_song(self._track(k))]     # calm enough and the calmest one stands in
            keys = [k for k in keys if k == m["key"] or k in calm] if calm else keys
        if m["key"] not in self._recent[-1:]:                  # 2026-12-12 user: it went back to a song 2 songs later -
            self._starts = [x for x in getattr(self, "_starts", []) if now - x[0] < 3600] + [(now, m["key"])]
            self._recent = [k for k in self._recent if k != m["key"]] + [m["key"]]   # never one of the last 10
            try:
                wall = lambda t_: time.time() - (time.monotonic() - t_)
                json.dump({"recent": [[k, time.time()] for k in self._recent[-30:]],
                           "starts": [[wall(t_), k] for t_, k in self._starts]}, open(_NET_RECENT, "w", encoding="utf-8"))
            except Exception:
                pass
        m["plays"] = collections.Counter(k for _, k in getattr(self, "_starts", []))   # this hour's song starts (feedback.plays)
        from .nn import state_in as SI
        if SI.ON:                                          # 2026-12-19: the state the music is in (the moves are built from it,
            st_ = self.state_fields(now)                   # and a net trained with it sees it)
            m.update({k_: v_ for k_, v_ in st_.items() if k_ not in ("since_move", "since_accent")})
        cands = CN.candidates_x(m, 5, self._rng, pool=keys)   # 2026-12-15 audit: no "not one of the last 10" filter; m["plays"] is its input
        sc, ml, sg, x, mk, e, act = self._score(m, cands, now)
        sc, go = sc.float().cpu().numpy(), float(ml[0])
        if _move_now() and getattr(net, "go_", 0):         # (CONDUCTOR_MOVE_NOW: _free reads it; no other net ever carries it)
            m["go"] = go
        tr = None
        # shown as what it plays: the "punch in" / "echo out" slots hold AI blends too (2026-12-12)
        _kd = lambda c: "AI blend" if GR.SEAMLESS and c[6] in CN.SONG_CHANGE and "[" in c[0] and \
            GR.is_lead(c[0].split("[", 1)[1]) else c[6]
        _nm = lambda c: _kd(c) + c[0][len(c[6]):] if c[0].startswith(c[6]) else c[0]
        if TRACE or self.KEEP_SAY:                         # 2026-12-11: every decision, for the watch page
            o = np.argsort(-sc[1:])[:6] + 1
            tr = {"t": round(now, 2), "wall": round(time.time(), 2), "go": round(go, 3), "theta": round(float(theta), 3),
                  "cool": round(max(0.0, cooldown - (now - self._last_move)), 1), "stems_only": bool(stems_only),
                  "song_s": round(m["song_s"], 1), "pos": round(position, 1), "n": len(cands), "fight": bool(GR.FIGHT and CN.fight_on(m)),
                  "stay": round(float(sc[0]), 3), "mo": (m.get("mo") or [])[-3:], "sacc": round(float(m.get("since_accent", -1)), 1),
                  "top": [[_nm(cands[i])[:90], _kd(cands[i]), round(float(sc[i]), 3)] for i in o]}
            drv = None
            try:
                from .nn import thoughts as TH
                drv = TH.drivers(net, x[0], mk[0], e[0], mu, sd, past, slice(18 + act.shape[-1], 18 + act.shape[-1] + 5))
            except Exception:
                traceback.print_exc()
            if sg is not None:
                tr["sg"] = [round(float(v), 3) for v in sg[0].float().cpu()]
                tr["sched"] = bool(self._sched)
        def _tr(rule=None, song=None, **kw):
            if tr is not None:
                tr.update(kw)
                try:
                    tr["say"] = TH.say(tr, self.rows, self.gs.states, self.gs.params, CN.boss_now(m), self._rode, self._room,
                                       song, drv, rule)
                except Exception:
                    traceback.print_exc()
                self.said = tr
                if TRACE:
                    with open(TRACE, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(tr) + "\n")
        self._to_bar = CN._next_db(meta[m["key"]], m["pdec"])
        self._db = [float(x) for x in meta[m["key"]]["db"]]
        self._rode = self._room = None
        if sg is not None and not self._sched:             # ride the stems (not inside a stem-remix move)
            d_, b_, t_ = [float(v) for v in sg[0].float().cpu()]
            self._stems(t_, (d_ + b_) / 2, now, drums=d_, bass=b_, at=(m["key"], m["pdec"]))
        # 2026-12-15 audit: the old rule path (misfit, overdue, may-change gate, to-peak, cooldowns, forced bridges,
        # drumless entries) is deleted. The net's own pick is all there is.
        return self._free(m, cands, sc, now, position, stems_only, _tr, _nm, _kd, meta)

    def _score(self, m, cands, now):
        """The heavy part of a decision, on the net's device: every candidate move rendered (gpu_render), its inputs
        built and scored by the net. -> (scores, move-now, stem gains or None, x, mask, song inputs, actions)."""
        import torch
        from .nn import conductor_net as CN, gpu_render as G
        from .nn.decisions import TMAX, TICK, _action
        from .nn import state_in as SI
        net, mu, sd, theta, cooldown, past, cal = self._net
        dev = past.device
        A = len(cands)
        with torch.no_grad():
            P = G.render_batch([c[1] for c in cands], 30.5, chunk=8)   # 8 at a time: the same numbers, a quarter of the card's memory (32 until 2026-12-23)
            H = G.features_batch(P, TMAX)
            del P
            H[..., :5] = H[..., :5] * cal[:, 0] + cal[:, 1]
            live = torch.arange(TMAX, device=dev) < m["T"]
            H[..., 5] = live.float()
            H[..., :5] *= live[None, :, None].float()
            act = torch.tensor(np.stack([_action(c[2], c[3], "", TMAX) for c in cands])).to(dev)
            game = torch.tensor(m["game"]).to(dev)[None].expand(A, -1, -1)
            x = torch.cat([game, act, H], -1)
            nend = getattr(net, "end_", 0)                 # 2026-12-18: mission-end inputs (nn/mission_end.py); 2026-12-19: then
            nst, nair = getattr(net, "state_", 0), getattr(net, "air_", 0)   # its own state, then the airlocks: the last columns
            if mu.shape[0] - nend - nst - nair > x.shape[-1]:   # net trained with the song event map (nn/event_feats.py)
                from .nn import event_feats as EF
                nf = getattr(net, "fore", 0)
                x = torch.cat([x, EF.ticks([c[1] for c in cands], TMAX, ncol=mu.shape[0] - x.shape[-1] - nf - nend - nst - nair).float() / 255.0], -1)
                if nf:                                     # what it foresees (nn/foresee.py), up to now
                    fx = self.sight.strip(now, int(CN.DEC / TICK), TMAX) if self.sight is not None else np.zeros((TMAX, nf), np.float32)
                    x = torch.cat([x, torch.from_numpy(fx).to(dev)[None].expand(A, -1, -1)], -1)
            if nend:                                       # in the victory cutscene / on the results screen / since victory
                fe = self._end.strip(now, TMAX, TICK, CN.DEC) if self._end is not None else np.zeros((TMAX, nend), np.float32)
                x = torch.cat([x, torch.from_numpy(np.ascontiguousarray(fe[:, :nend])).to(dev)[None].expand(A, -1, -1)], -1)
            if nst:                                        # what it has playing and already did (nn/state_in.py)
                fs = SI.feats(m, TMAX, TICK, CN.DEC)
                x = torch.cat([x, torch.from_numpy(np.ascontiguousarray(fs[:, :nst])).to(dev)[None].expand(A, -1, -1)], -1)
            if nair:                                       # in a gate / the start zone / since the last gate (nn/airlock.py)
                fa = self._air.strip(now, TMAX, TICK, CN.DEC) if self._air is not None else np.zeros((TMAX, nair), np.float32)
                x = torch.cat([x, torch.from_numpy(np.ascontiguousarray(fa[:, :nair])).to(dev)[None].expand(A, -1, -1)], -1)
            mk = live[None].expand(A, -1)
            e = torch.tensor(CN.e_rows(m, cands, net.ne_)).to(dev)
            if net.has_stems:
                sc, ml, sg = net(((x - mu) / sd) * mk[..., None] * past, mk, e, stems=True)
            else:
                sc, ml = net(((x - mu) / sd) * mk[..., None] * past, mk, e, both=True)
                sg = None
        return sc, ml, sg, x, mk, e, act

    def _free(self, m, cands, sc, now, position, stems_only, _tr, _nm, _kd, meta):
        """2026-12-13 user: "no administration shackles". The net's own pick, staying included: no masks, no cooldown, no
        forced moves. Only what the player can't do is left out (a blend that can't be built, a move on top of a running one).
        The one safety net: a song about to stop dead is left by its best move, and the log says so."""
        from .nn import conductor_net as CN, state_in as SI
        tiers = getattr(self._net[0], "tiers", False)
        if stems_only and not tiers and not m.get("blend") and not SI.MUSIC_BACK:
            _tr(out="stems only")
            return None
        sc = np.where([c[0].endswith("stays)") for c in cands], -1e9, sc)
        tt_ = os.environ.get("CONDUCTOR_TIER_TEST")         # test only: favour one kind of layer / insert
        if tiers and tt_ and now - self._last_accent > 6:
            sc = np.where([c[0].startswith(tt_) and not c[0].endswith("stays)") for c in cands], sc + 100, sc)
        if SI.MUSIC_BACK and os.environ.get("CONDUCTOR_BACK_TEST", "0") == "1":   # test only: music back whenever it is on offer
            sc = np.where([SI.is_back(c) for c in cands], sc + 100, sc)
        if stems_only:                                     # a blend is running: only a layer can go on top of it -
            ok = ("layer", CN.CUT_LABEL) if tiers else (CN.CUT_LABEL,)   # or its own "land now" (CUT_BLEND; else not in the list)
            # (2026-12-19: and "music back", which ends a level move; state_in.playable_busy is the same rule for training)
            ins = tiers and SI.insert_over_blend(m, CN.DEC)   # CONDUCTOR_INSERT_OVER_BLEND: = state_in.playable_busy's extra row
            sc = np.where([i == 0 or c[6] in ok or SI.is_back(c) or (ins and c[6] == "insert") for i, c in enumerate(cands)], sc, -1e9)
        mask, must = self._ask(m, cands)
        if mask is not None:                               # standalone mode: what the player asked for
            sc = np.where(mask, sc, -1e9)
            if sc.max() <= -1e8:
                _tr(out="hold")
                return None
        # 2026-12-28: a mask that forces nothing (the hub, a calm song playing) leaves "move now?" to the net; it was skipped
        if (mask is None or (self._hub_calm(m) and not must)) and "go" in m and _move_now():   # 2026-12-19 (CONDUCTOR_MOVE_NOW): its "move now?" output decides
            if not m["go"] > 0.0:                          # whether; the scores then only say which move (never "stay")
                _tr(out="stems only" if stems_only else "hold", move_now="stay")
                return None
            sc = sc.copy()
            sc[0] = -1e9
            if sc.max() <= -1e8:                           # it says move and nothing can be played now
                _tr(out="stems only" if stems_only else "hold", move_now="no move on offer")
                return None
        k = int(np.argmax(sc))
        if k == 0:
            _tr(out="stems only" if stems_only else "hold")
            return None
        if cands[k][6] in ("layer", "insert"):             # 2026-12-14: a piece of the song on top / a short insert (reflex.play_net)
            r = self.soft.play_net(cands[k][0], now) if self.soft is not None else None
            if r is None:
                _tr(out="hold", pick=_nm(cands[k])[:120])
                return None
            self._last_accent = now
            if cands[k][6] == "insert":                    # nothing else starts under it
                bar = float(np.median(np.diff(meta[m["key"]]["db"]))) if len(meta[m["key"]]["db"]) > 8 else 2.0
                self._busy_until = max(self._busy_until, now + r[1] + int(cands[k][0].split(" ")[1]) * bar + 0.5)
            self._note(cands[k], now, cands[k][6], now + r[1], self._busy_until if cands[k][6] == "insert" else now + r[1])
            _tr(out="MOVE", pick=_nm(cands[k])[:120], kind=cands[k][6], cue=r[0])
            self._n += 1
            print(f"♪ net: {cands[k][0]} ({r[0]}, in {r[1]:.1f} s)", flush=True)
            return None
        cue = self._cue(cands[k], m, now, position)
        if cue is not None:                                # a blend / jump: runs from its switch until the player is free again
            self._note(cands[k], now, "blend", now + float(cue.delay), self._busy_until)
            self._plan = (now, cands[k][1], float(cands[k][4]))   # renders log what is heard on the way (nn/heard.py)
        to_song = cands[k][5] if cands[k][6] in CN.SONG_CHANGE else None
        _tr(rule=None, song=meta[to_song]["title"] if to_song in meta else None, out="MOVE", pick=_nm(cands[k])[:120],
            kind=_kd(cands[k]), cue=cue.describe()[:160] if cue is not None and cue.action != "layer" else "stem remix")
        self._n += 1
        print(f"♪ net: {_nm(cands[k])}", flush=True)
        self._last_move = now
        if getattr(self, "_leave", None) is not None and cue is not None and cands[k][6] in CN.SONG_CHANGE:
            cue.forced = "downvote"                            # the change log tags it (marks / reward tools leave it out)
            self._leave = None
        try:                                               # the AI strip marks the jump / new song (2026-12-15: it was
            from . import ai_strip                         # only ever sent from the old rule path)
            if ai_strip.CURRENT is not None and cue is not None and cue.action != "layer":
                ai_strip.CURRENT.move(time.monotonic(), "song" if cands[k][6] in CN.SONG_CHANGE else "jump")
        except Exception:
            pass
        return cue

    def _blend_now(self, m, now):
        """{"at": song time its running blend lands on} while that blend plays, else None (conductor_net.blend_running).
        It plays from the player's switch onto it - seen in the timeline: the playing segment began near the blend's
        first second of the new song - until the landing, or until anything else moves the music."""
        b = self._blend
        if b is None:
            return None
        p, cur = m["pdec"], m["cur"]
        if not b["on"]:
            if now - b["made"] > 30.0:                     # it never started
                self._blend = None
            elif m["key"] == b["key"] and m["pre"] and cur["t0"] > 0.0 and abs(float(cur["at"]) - b["start"]) < 1.5:
                b["on"] = True
        if not b["on"]:
            return None
        if m["key"] != b["key"] or not (b["start"] - 1.5 <= p < b["at"] - 0.05):
            self._blend = None
            return None
        return {"at": b["at"]}

    # ── the net's move -> the live player's Cue ─────────────────────────────────────────────────────────────
    def _cue(self, c, m, now, position):
        from .nn import conductor_net as CN, gpu_routes as GR
        name, segs, route, seams, ct, kb, label = c[:7]
        DEC = CN.DEC
        cur_tr = self._track(m["key"])
        npre = len(m["pre"])
        from .nn import state_in as SI
        if SI.MUSIC_BACK and SI.is_back(c):                # "music back on the next bar": ends the level move that is on
            return self._back(c, now)
        if label == "stem remix":                          # a stem move on the playing song: its gain curves
            g = (segs[npre].get("gains") or {})
            rest_ = _rest_noclip() and name.startswith("dj: music out")
            # (2026-12-19, REST_NOCLIP: the + 40 s cut off the end of a 16-bar rest in a slow song - the player then got
            # "out" and "back" 0.6 s apart. With the switch every point of the move is kept.)
            ts = sorted({p[0] for v in g.values() for p in v if DEC - 1 <= p[0] <= DEC + (1e3 if _rest_noclip() else 40)})
            val = lambda nm, t: float(np.interp(t, [p[0] for p in g.get(nm) or [(0, 1.0)]],
                                                [p[1] for p in g.get(nm) or [(0, 1.0)]]))
            # 2026-12-11 DJ moves: top -> melody, drums+bass layer -> the louder of the two, drums alone on top of it
            # (a "drums only" build keeps the bass live: the player can take drums out, not bass alone)
            def _lay(t):
                d_, b_ = val("drums", t), val("bass", t)
                L_ = max(d_, b_)
                return L_, (d_ / L_ if L_ > 1e-3 else 1.0)
            if "drums" in g or "bass" in g:
                self._sched = [(now + (t - DEC), val("top", t)) + _lay(t) for t in ts]
                self._sched.append((now + max(ts[-1] - DEC, 0) + 0.1 if ts else now, 1.0, 1.0, 1.0))
            else:                                          # the older top-only drops: as before, 0.4 s fades
                self._sched = [(now + (t - DEC), val("top", t), (val("drums", t) + val("bass", t)) / 2) for t in ts]
                self._sched.append((now + max(ts[-1] - DEC, 0) + 0.1 if ts else now, 1.0, 1.0))
            self._busy_until = self._sched[-1][0]
            if hasattr(self.player, "schedule_levels"):        # 2026-12-12: timed by the audio itself, on the song's bar
                pts, was = [], None
                for i_, t in enumerate(ts):
                    lv = (val("top", t),) + (_lay(t) if "drums" in g or "bass" in g else ((val("drums", t) + val("bass", t)) / 2, 1.0))
                    if was is not None and max(abs(a_ - b_) for a_, b_ in zip(lv, was)) > 1e-3:
                        t_a = ts[i_ - 1]
                        pts.append((m["pdec"] + (t_a - DEC),) + lv + (max(0.03, min(1.5 if rest_ else 0.4, t - t_a)),))   # (a rest: its own ramps, as rendered)
                    elif was is None and min(lv) < 0.999:          # it has already begun: from the next bar
                        pts.append((m["pdec"] + getattr(self, "_to_bar", 0.0),) + lv + (0.1,))
                    was = lv
                if was is not None and min(was) < 0.999:
                    pts.append((m["pdec"] + (ts[-1] - DEC) + 0.1, 1.0, 1.0, 1.0, 0.05))
                if pts and "drums" not in g and "bass" not in g:   # the older drops run on fixed seconds: onto the bars,
                    pts = self._on_bars(pts, m["pdec"] + 0.05)     # at least one whole bar out
                if pts:
                    self._busy_until = max(now, now + pts[-1][0] - m["pdec"])
                self.player.schedule_levels(pts)
                self._sched = [(self._busy_until, None)]           # only says "a move is on"
                sch_ = [(now + (p_[0] - m["pdec"]), p_[2] * p_[3], p_[2], p_[1], p_[4]) for p_ in pts]
            else:                                                  # (game time, drums, bass, melody, fade) of each step
                sch_ = [(x_[0], x_[2] * (x_[3] if len(x_) > 3 else 1.0), x_[2], x_[1], 0.05 if len(x_) > 3 else 0.4) for x_ in self._sched]
            if self._tracking() or self._moves_log is not None:
                self._note(c, now, "rest" if name.startswith("dj: music out") else "remix", sch_[0][0] if sch_ else now,
                           self._busy_until, sch_)
            return None
        if cur_tr is None:
            return None
        self._blend = None                                         # a new move: the blend before it is over
        a0 = segs[npre] if len(segs) > npre else None              # A as it was, up to the switch
        tj = float(a0["t1"]) if a0 is not None and a0["key"] == m["key"] and a0["t1"] < 1e3 else float(ct)
        delay = max(0.0, tj - DEC)
        at = position + delay
        if a0 is not None and a0["key"] == m["key"] and a0["t1"] < 1e3:
            # 2026-12-11: switch at A's song time as the net planned it (on its grid), not now + delay - the player
            # position runs a block ahead of the decision, which put seams ~100 ms off the beat (G5)
            at = float(a0["at"]) + (tj - float(a0["t0"])) * float(a0.get("rate", 1.0))
        ai = GR.SEAMLESS and "[" in name and GR.is_lead(name.split("[", 1)[1])   # an AI blend, whatever slot it's in
        jb = label == "jump point" and "[" in name                 # JUMP_BLEND: a jump built by the blend builder plays as that blend
        if not ai and not jb and (label in ("jump point", "own build/bridge") or (kb == m["key"] and not label.startswith("in-song "))):
            nxt = next((s for s in segs[npre + 1:] if s["t0"] >= tj - 1e-3 and s["key"] == m["key"]), None)
            if nxt is None:
                return None
            self._busy_until = now + delay + 1.0
            fade = float(nxt.get("fade_in") or 0.3) if GR.SEAMLESS and label == "jump point" else 0.3   # as trained
            cue = Cue(cur_tr, float(nxt["at"]), fade, delay, "net:" + label.replace(" ", "_"), at=at,
                      curve="linear", style="seam")
            if label == "own build/bridge":                # into a drop: the label holds to the drop (as the StateDirector did)
                cue.lead_drop = self._drop_at(cur_tr, m["key"], segs[npre + 1:], float(ct))
            return cue
        tr_b = self._track(kb)
        if tr_b is None:
            return None
        style, entry = GR.JOIN_SET.get(label.replace("in-song ", "", 1), ("xfade1", "direct"))   # in-song: same joins
        if ai:
            entry = "lead"
        used = name.split("[", 1)[1].split("]", 1)[0] if "[" in name else style
        # 2026-12-10: B's song time at the switch from its open-ended segment (B from the switch on), and the landing
        # from the move itself (ct) - the old landing (that segment's t0) was the switch for layered blends, so AI
        # blends went out short and without their lead; for in-song blends A's own segments share B's key
        full = next((s for s in reversed(segs[npre:]) if s["key"] == kb and s["t1"] >= 1e3), None)
        if full is None:
            return None
        land = float(ct)
        start = float(full["at"]) + (tj - float(full["t0"])) * float(full.get("rate", 1.0))
        p = tr_b._period()
        lead = entry == "lead" and land > tj + 0.5
        if lead:
            dur = land - tj
        else:
            dur = 4 * p * int(used[-1]) + 0.05 if used.startswith("xfade") and used[-1].isdigit() else 4 * p
        self._busy_until = now + delay + max(dur, 1.0) + 1.0
        if CN.TRACK_BLEND and lead:                                  # where it lands, for a later "land now"
            self._blend = {"key": kb, "start": max(0.0, start), "made": now, "on": False,
                           "at": float(full["at"]) + (land - float(full["t0"])) * float(full.get("rate", 1.0))}
        if used == "cut":
            return Cue(tr_b, max(0.0, start), 0.1, delay, "net:" + label.replace(" ", "_"), at=at, style="punch")
        r = {"style": used, "dur": float(dur), "lead": bool(lead), "fallback": "blend"} if 0.5 <= dur <= 20 else None
        return Cue(tr_b, max(0.0, start), min(4.0, max(0.5, dur)), delay, "net:" + label.replace(" ", "_"), at=at,
                   style="blend", route=r)

    def _drop_at(self, tr, key, segs, ct):
        """Song time where an own build lands, when it lands on a drop (an intense part, or one of the song's energy
        jumps); else None."""
        try:
            from .nn import conductor_net as CN
            from .song_roles import role_of
            s_ = next((s for s in segs if s["key"] == key and s["t0"] <= ct + 1e-3 < s["t1"]), None)
            if s_ is None:
                return None
            at = float(s_["at"]) + (ct - float(s_["t0"])) * float(s_.get("rate", 1.0))
            near = any(abs(d - at) <= 2.0 for d in CN._meta().get(key, {}).get("drops") or [])
            return at if near or role_of(tr.segment_at(at + 0.05)) in ("skirmish", "horde", "peak") else None
        except Exception:
            return None

    def _back(self, c, now):
        """The net's "music back on the next bar" (plan B2): the level move that is on ends on the next bar line, every
        part back in. The player cuts its own schedule short (open_levels); where it has none - an older player, or the
        parts are simply down - the levels are set on that bar line directly. (Not through _stems: it reads a level of 0
        as "full" and would do nothing.)"""
        from .nn import conductor_net as CN
        tb = now + max(0.0, float(c[4]) - CN.DEC)
        pl = self.player
        try:
            opened = bool(pl.open_levels()) if hasattr(pl, "open_levels") else False
        except Exception:
            opened = False
        self._sched = []                                   # (a waiting level change is dropped while a schedule is on)
        if not opened:
            def _go():
                if hasattr(pl, "set_melody"):
                    pl.set_melody(1.0, 0.05)
                    pl.set_layer(1.0, 0.05)
                if hasattr(pl, "set_drums"):
                    pl.set_drums(1.0, 0.05)
            self._ride = (tb, _go)
        self._busy_until = now
        if self._tracking():                               # its state: the move on now ends at the bar line
            self._runs = [(k_, a_, min(b_, tb), [(tb, 1.0, 1.0, 1.0, 0.05)]) if k_ in ("rest", "remix") and b_ > now else (k_, a_, b_, s_)
                          for k_, a_, b_, s_ in self._runs]
        self._run = None
        self._note(c, now, "back", tb, tb)
        return None

    # 2026-12-11 user: "the volume adjustments are nuts - instant up and down, too often. There needs to be momentum,
    # an easing curve, dampening - unless the horde instantly begins, then bang up." The net's raw stem output is
    # smoothed (EMA), changes under a dead-band are ignored, a new level waits >= HOLD s after the last one, and
    # every change eases (up over EASE_UP s, down over EASE_DOWN s). A real surge (crowd jumps by 6+ to 12+ within
    # 3 s and the net wants much more) goes straight up.
    ST_TAU, ST_DEAD, ST_HOLD = 3.0, 0.15, 4.0
    EASE_UP, EASE_DOWN, BANG = 2.5, 4.0, 0.3

    def _levels_now(self):
        """(drums, bass, melody) as the player has them."""
        v = [getattr(self.player, n, 1.0) for n in ("_drums_target", "_layer_target", "_mel_target")]
        dr, lay, mel = [1.0 if x is None else float(x) for x in v]
        return lay * dr, lay, mel

    def _stems(self, top, rhythm, now=None, drums=None, bass=None, at=None):
        """Stem head -> player. 2026-12-15 audit ("zero hard-coded anything"): no smoothing, dead-band, hold, surge jump or
        stem-room override any more - the net's levels as it gives them, from the next bar line, with a short fade so
        the change doesn't click. Three levers: top (melody), drums + bass (layer), drums alone on top of the layer."""
        pl = self.player
        if not hasattr(pl, "set_melody"):
            return
        if drums is not None and bass is not None:
            lay = max(float(drums), float(bass))
            dr = float(drums) / lay if lay > 1e-3 else 1.0
        else:
            lay, dr = float(rhythm), 1.0
        want = [float(top), lay, dr]
        now = time.monotonic() if now is None else float(now)
        cur = [getattr(pl, "_mel_target", 1.0) or 1.0, getattr(pl, "_layer_target", 1.0) or 1.0,
               getattr(pl, "_drums_target", 1.0) or 1.0]
        if max(abs(want[i] - cur[i]) for i in range(3)) < 0.01:
            return
        has_dr = hasattr(pl, "set_drums")

        def _go(vals=want):
            pl.set_melody(vals[0], self.FADE, ease=True)
            pl.set_layer(vals[1], self.FADE, ease=True)
            if has_dr:
                pl.set_drums(vals[2], self.FADE, ease=True)
        self._ride = (now + getattr(self, "_to_bar", 0.0), _go)
        self._rode = want

    FADE = 0.5                                             # mechanics: a level change without a click

    def _on_bars(self, pts, lo):
        """Every point of a stem move on a bar line of the playing song, each at least a bar after the one before."""
        db = getattr(self, "_db", None) or []
        if len(db) < 8:
            return pts
        bar, out = float(np.median(np.diff(db))), []
        for p in pts:
            c = [x for x in db if x >= lo]
            if not c:
                return out + [(max(p[0], lo),) + tuple(p[1:])]
            t = min(c, key=lambda x: abs(x - p[0]))
            out.append((t,) + tuple(p[1:]))
            lo = t + 0.9 * bar
        return out

    def _apply_sched(self, now):
        rd = getattr(self, "_ride", None)                  # a level change waiting for its bar line
        if rd is not None and (now >= rd[0] - 0.05 or self._sched):
            self._ride = None
            if not self._sched:
                rd[1]()
        while self._sched and self._sched[0][0] <= now:
            it = self._sched.pop(0)
            if it[1] is None:
                continue
            top, rhythm = it[1], it[2]
            pl = self.player
            if hasattr(pl, "set_melody"):
                pl.set_melody(top, 0.4 if len(it) < 4 else 0.05)
                pl.set_layer(rhythm, 0.4 if len(it) < 4 else 0.05)
            if len(it) >= 4 and hasattr(pl, "set_drums"):
                pl.set_drums(it[3], 0.05)                  # on the downbeat, a hard DJ cut


# ── offline test: a recorded mission through the live path (no game, no audio) ─────────────────────────────────
class _TestPlayer:
    """moments._Player bookkeeping + the LocalPlayer calls the net makes."""
    def __init__(self):
        from .moments import _Player
        self.p, self.now, self.calls = _Player(), 0.0, []

    def now_playing(self):
        return self.p.t

    def position(self):
        return self.p.pos(self.now)

    def play(self, cue):
        self.p.play(cue, self.now)

    def set_melody(self, level, seconds=0.5):
        self._mel_target = level
        self.calls.append(("melody", round(level, 2)))

    def set_layer(self, level, seconds=0.6):
        self._layer_target = level
        self.calls.append(("layer", round(level, 2)))

    def set_drums(self, level, seconds=0.05):
        self.calls.append(("drums", round(level, 2)))


def test(rec: str | None = None, minutes: float = 3.0) -> dict:
    """Replay a recording's game events (as moments.replay) into a NetDirector; every cue must be playable."""
    import contextlib
    import glob
    import io
    from . import moments as M
    from .profile import GameState, Profile
    from .train_libs import _libs
    files = sorted(glob.glob(os.path.join(HERE, "recordings", "darktide_*.jsonl")), key=os.path.getmtime, reverse=True)
    path = next(f for f in files if rec is None or rec in f)
    ev = M._events(path)
    span = next(s for s in M._missions(ev) if s[1] - s[0] > 120)
    lib = next(iter(_libs().values()))[0]
    d = NetDirector(lib)
    gs = GameState(Profile.load(os.path.join(HERE, "profiles", "darktide.json")))
    pl = _TestPlayer()
    d.gs, d.player = gs, pl
    k, now, cues, t_wall = 0, span[0] - 1.0, [], time.time()
    end = min(span[1], span[0] + minutes * 60)
    while now < end:
        pl.now = now
        while k < len(ev) and ev[k][0] <= now:
            gs.apply(ev[k][1], ev[k][0])
            k += 1
        pl.p.step(now)
        if pl.p.pend is None:
            with contextlib.redirect_stdout(io.StringIO()):
                cue = d.tick(gs.intent(now), now, pl.position())
            if cue is not None:
                assert cue.track is not None and cue.start >= 0 and cue.delay >= 0, cue
                cues.append({"t": round(now - span[0], 1), "net": d.net_active, "cue": cue.describe(),
                             "route": cue.route})
                pl.play(cue)
        now += 0.2
    # every song-change join the net can pick, built at this last moment: each must become a playable Cue
    joins = []
    m = d._moment(now, pl.position())
    if m is not None:
        from .nn import conductor_net as CN, gpu_routes as GR
        for c in CN.candidates(m, 3, random.Random(1), pool=list(d._keys())):
            if c[6] in GR.JOIN_SET:
                cue = d._cue(c, m, now, pl.position())
                assert cue is not None and cue.track is not None and cue.start >= 0, (c[0], cue)
                joins.append({"move": c[0][:70], "cue": cue.describe()[:110], "route": cue.route})
    d._release()
    net_cues = [c for c in cues if c["net"]]
    return {"recording": os.path.basename(path), "minutes": round((end - span[0]) / 60, 1),
            "net in charge": d.net_active or bool(net_cues), "errors": d.errors, "decisions logged": d._n,
            "cues (net)": len(net_cues), "cues (calm start)": len(cues) - len(net_cues),
            "stem calls": len(pl.calls), "secs": round(time.time() - t_wall, 1), "first cues": net_cues[:8],
            "song-change joins built": joins}


def snippet(rec: str, mission: int = 0, t0: float = 0.0, minutes: float = 5.0, audio: bool = True, trace=None,
            recent: str | None = None, seed: int | None = None, out_dir: str | None = None, tag: str | None = None) -> dict:
    """2026-12-10 user: the shadow replay isn't what the game plays - listen to the REAL live path.
    A recorded mission's game events -> NetDirector (as app.py drives it) -> the real LocalPlayer (no sound card),
    pulled block by block in game time. The mp3 is what the game would have played (builds are instant offline,
    so a join the live player would miss in time is heard here as built).
    audio=False: no mp3 / report files (nn/rollout.py: only what the net had playing is wanted); trace(now, director,
    player, cue) is called every step; recent = where this session's first-song memory is kept instead of the usual file.
    2026-12-19: seed = this render's dice (director.reseed; wins over CONDUCTOR_DIRECTOR_SEED); out_dir / tag = where the
    mp3 and its json go and what they are called (default review/live_sim/live_<rec>_m<mission>_<t0>s)."""
    import contextlib
    import glob
    import io
    import subprocess
    import soundfile as sf
    import numpy as np
    from . import moments as M
    from .players import LocalPlayer
    from .profile import GameState, Profile
    from .train_libs import _libs
    files = sorted(glob.glob(os.path.join(HERE, "recordings", "darktide_*.jsonl")))
    path = next(f for f in files if rec in f)
    ev = M._events(path)
    span = [s for s in M._missions(ev) if s[1] - s[0] > 120][mission]
    lib = next(iter(_libs().values()))[0]
    d = NetDirector(lib)
    if seed is not None:
        d.reseed(int(seed))
    d._moves_log = []                                      # every move it makes, for the report (logging only)
    # 2026-12-11 user: two missions of one session opened on the same song - the live app keeps its recent-song
    # memory across a session; a fresh director per snippet did not. Earlier missions' songs of this recording count.
    rpath = recent or os.path.join(HERE, "cache", f"snippet_recent_{rec}.json")
    try:
        played = json.load(open(rpath, encoding="utf-8"))
    except (OSError, ValueError):
        played = {}
    by_path = {t.path: t for t in lib.tracks}
    for mk in sorted(played, key=int):                     # (the calm start keeps away from them)
        if int(mk) < mission:
            for tp in played[mk]:
                k_ = _known_key(by_path[tp]) if tp in by_path else None
                if k_ is not None:
                    d._recent = [x for x in d._recent if x != k_] + [k_]
    mine = []
    gs = GameState(Profile.load(os.path.join(HERE, "profiles", "darktide.json")))
    pl = LocalPlayer(stream=False, log=False)
    if not audio and os.environ.get("CONDUCTOR_DRY", "1") == "1":   # 2026-12-21: nobody hears it: keep time, mix nothing (dry.py)
        from . import dry
        dry.mute(pl)
    pl.play = lambda cue: (pl.set_layer(cue.layer if cue.layer is not None else 1.0, 0.25) if cue.action == "layer"
                           else pl.set_loop(cue.loop) if cue.action == "loop" else pl._start(cue))
    d.gs, d.player = gs, pl
    d.card_only = True                                     # 2026-12-22: 11 of 54 replays went on on the processor, unnoticed
    # 2026-12-15: the game's moments (reflex.Moments) and the net's layers / inserts, as app.py wires them. Without
    # this the render's net never saw a moment and could never play a hit, so hits were never checked here.
    rf, sight, hits = None, None, []
    if os.environ.get("CONDUCTOR_SNIPPET_MOMENTS", "1") == "1" and hasattr(pl, "accent"):
        from .reflex import Reflex
        rf = Reflex(pl)
        rf.at_once = True                                 # 2026-12-21: a song's hits are there when it starts, at any replay speed
        rf.m.hist = collections.deque(maxlen=100000)      # the whole render's moments, for the report
        try:
            from .nn.foresee import Sight
            sight = Sight.of(os.environ.get("CONDUCTOR_MODEL") or os.path.join(HERE, "models", "conductor_net.pt"))
        except Exception:
            sight = None
        d.sight = sight
        rf.m.sight = sight if sight is not None and sight.at else None
        d.soft = rf
        _pn = rf.play_net

        def _play_net(name, t_):
            r = _pn(name, t_)
            if r is not None and t_ >= rec_from:
                mo = rf.m.hist[-1] if rf.m.hist else None
                hits.append({"t": round(t_ - rec_from, 1), "move": name, "what": r[0], "in": round(float(r[1]), 2),
                             "last moment": None if mo is None else [round(t_ - mo[0], 1), mo[1], mo[2]]})
            return r
        rf.play_net = _play_net
    SR, step = pl.SR, 0.1
    from .nn import feedback as FB_, gpu_routes as GR_
    S_, kc_ = GR_.struct(), {}

    def _part(tr_, pos_):
        """Index into feedback.ROLES of the song part at this position; -1 nothing playing; -2 not known."""
        if tr_ is None or pos_ is None:
            return -1
        tp_ = getattr(tr_, "path", None)
        if tp_ not in kc_:
            kc_[tp_] = _known_key(tr_)
        st_ = S_.get(kc_[tp_])
        sec_ = GR_.part_at(st_, float(pos_)) if st_ is not None else None
        return FB_.ROLES.index(sec_[2]) if sec_ is not None and sec_[2] in FB_.ROLES else -2
    from .nn import heard as HD_, conductor_net as CN_

    def _heard():
        """What is heard now while a move is on its way to its landing (0 calm, 1 between, 2 intense); -2 otherwise."""
        pn_ = getattr(d, "_plan", None)
        tc_ = None if pn_ is None else CN_.DEC + now - pn_[0]
        if tc_ is None or not CN_.DEC <= tc_ < pn_[2]:
            return -2
        return int(HD_.heard(pn_[1], [tc_])[0])
    rec_from, end = span[0] + t0, min(span[1], span[0] + t0 + minutes * 60)
    now, k, out, log, quiet, timeline = span[0] - 1.0, 0, [], [], io.StringIO(), []
    while now < end:
        while k < len(ev) and ev[k][0] <= now:
            gs.apply(ev[k][1], ev[k][0])
            if rf is not None:
                e_ = ev[k][1]
                if sight is not None:
                    sight.event(e_.kind, e_.data, ev[k][0])
                with contextlib.redirect_stdout(quiet):
                    rf.event(e_.kind, e_.data, ev[k][0], on=True)
            k += 1
        if rf is not None:
            with contextlib.redirect_stdout(quiet):
                if sight is not None:
                    sight.tick(now)
                rf.tick(now, on=True)
        cue = None
        if not pl.busy():
            with contextlib.redirect_stdout(quiet):
                cue = d.tick(gs.intent(now), now, pl.position())
                if cue is not None:
                    cur = pl.now_playing()
                    log.append({"t": round(now - rec_from, 1), "net": d.net_active, "cue": cue.describe()[:140],
                                "reason": cue.reason, "style": cue.style, "fade": cue.fade,
                                "join": (cue.route or {}).get("style"), "layered": bool((cue.route or {}).get("layered")),
                                "same_song": cur is not None and cue.track is not None and cue.track.path == cur.path,
                                "action": cue.action, "beat_phase_ms": _phase_ms(cur, cue), "at": cue.at, "start": cue.start,
                                "title": getattr(cue.track, "title", None),   # goal_check's bar grid (2026-12-19)
                                "delay": float(cue.delay), "dur": (cue.route or {}).get("dur"), "lead": (cue.route or {}).get("lead"),
                                "key": _known_key(cue.track) if cue.track is not None else None,
                                "song_s": round(now - getattr(d, "_song", (None, now))[1], 1),
                                "song_len": round(float(cur.duration), 1) if cur is not None else None})
                    pl.play(cue)
                    tp = getattr(cue.track, "path", None)
                    if tp and (not mine or mine[-1] != tp):
                        mine.append(tp)
        if trace is not None:
            trace(now, d, pl, cue)
        with pl._lock:
            b = pl._block(int(step * SR))
        if now >= rec_from:
            if audio:
                out.append(b)
            g = gs.params.get
            lt_, dt_ = getattr(pl, "_layer_target", 1.0), getattr(pl, "_drums_target", 1.0)
            np_, pp_ = pl.now_playing(), pl.position()
            timeline.append([round(now - rec_from, 2), float(g("foe_20", 0) or 0), float(g("kills_5s", 0) or 0),
                             float(getattr(pl, "_mel_target", 1.0) or 0), float(getattr(pl, "_layer_target", 1.0) or 0),
                             int(gs.intent(now) == "boss" or gs.states.get("music_combat") == "boss"),
                             (1.0 if lt_ is None else float(lt_)) * (1.0 if dt_ is None else float(dt_)),
                             _part(np_, pp_), _part(np_, None if pp_ is None else float(pp_) + 12.0), _heard()])
        now += step
    d._release()
    played[str(mission)] = mine
    json.dump(played, open(rpath, "w", encoding="utf-8"), indent=1)
    stems = sum(1 for l in quiet.getvalue().splitlines() if "MISSED" in l)
    if not audio:
        return {"recording": rec, "mission": mission, "span": [float(span[0]), float(end)], "errors": d.errors,
                "missed joins": stems, "cues": len(log), "layers": len(hits)}
    tag = tag or f"live_{rec}_m{mission}_{int(t0)}s"
    od = out_dir or os.path.join(HERE, "review", "live_sim")
    os.makedirs(od, exist_ok=True)
    wav = os.path.join(od, tag + ".wav")
    sf.write(wav, np.concatenate(out), SR)
    mp3 = wav[:-4] + ".mp3"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-b:a", "192k", mp3], check=True)
    os.remove(wav)
    rep = {"mp3": mp3, "recording": rec, "mission": mission, "t0": t0, "minutes": minutes, "errors": d.errors,
           "missed joins": stems, "cues": log, "timeline": timeline, "layers": hits,
           "moments": sorted([{"t": round(x - rec_from, 2), "name": n_, "tier": r_} for x, n_, r_ in (rf.m.hist if rf is not None else [])
                              if x >= rec_from] + [{"t": h["t"], "name": "net", "move": h["what"], "delay": h["in"]} for h in hits],
                             key=lambda x: x["t"]),
           "timeline cols": ["t", "foe_20", "kills_5s", "top (melody) target", "drums+bass (layer) target", "boss",
                             "drums target", "part", "part ahead", "heard"],
           "part roles": list(FB_.ROLES),                  # "part" / "part ahead" (12 s on): index into these; -1 nothing playing, -2 not known
           "net moves": [{"t": round(x["t"] - rec_from, 2), "kind": x["kind"], "name": x["name"], "at": round(x["at"] - rec_from, 2),
                          "until": round(x["until"] - rec_from, 2)} for x in (d._moves_log or []) if x["t"] >= rec_from]}
    if _mission_end():                                         # 2026-12-18: victory / results screen in render seconds (mission_end check)
        from .nn import mission_end as ME
        rep["mission end"] = [{"victory": round(e["t_v"] - rec_from, 2), "results screen": round(e["t_r"] - rec_from, 2),
                               "loading": round(e["t_out"] - rec_from, 2)} for e in ME.ends(ev) if rec_from <= e["t_r"] <= end]
    json.dump(rep, open(mp3[:-4] + ".json", "w", encoding="utf-8"), indent=1, default=float)
    try:
        from .nn import goal_check
        rep["goals"] = goal_check.check(mp3[:-4] + ".json")
    except Exception as e:
        rep["goals"] = f"goal check failed: {e}"
    return {k: v for k, v in rep.items() if k not in ("timeline", "cues", "layers", "moments")} | {"cues": len(log), "layers": len(hits)}


def _phase_ms(cur, cue):
    """How far off the beat a switch lands: (A's switch point vs its nearest beat) - (B's entry vs its nearest beat).
    0 = both on the grid in phase."""
    try:
        if cur is None or cue.at is None or cue.track is None:
            return None
        grid = lambda tr: np.union1d(np.asarray(tr.beats, float), np.asarray(getattr(tr, "downbeats", []) or [], float))
        ba, bb = grid(cur), grid(cue.track)                  # jump points sit on downbeats (Beat This), not beats
        ea = cue.at - ba[np.argmin(np.abs(ba - cue.at))]
        eb = cue.start - bb[np.argmin(np.abs(bb - cue.start))]
        # phase is circular: +half a beat on A and -half a beat on B are in phase (was read as one whole beat off)
        p = float(np.median(np.diff(np.asarray(cur.beats, float)))) if len(cur.beats) > 2 else 0.0
        d = abs(ea - eb)
        if p > 0:
            d = d % p
            d = min(d, p - d)
        return round(float(1000 * d), 1)
    except Exception:
        return None


def _main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    a = sys.argv[1:]
    from .nn.gpu import job
    with job("net_director " + (a[0] if a else "test"), need_mb=2000):
        if a and a[0] == "rollout":                        # nn/rollout.py: what this net itself plays, for training
            from .nn import rollout
            print(json.dumps(rollout.main(a[1:]), indent=1, default=str))
        elif a and a[0] == "snippet":
            print(json.dumps(snippet(a[1], int(a[2]) if len(a) > 2 else 0, float(a[3]) if len(a) > 3 else 0.0,
                                     float(a[4]) if len(a) > 4 else 5.0), indent=1, default=str))
        else:
            print(json.dumps(test(a[1] if len(a) > 1 else None), indent=1, default=str))


if __name__ == "__main__":
    _main()
