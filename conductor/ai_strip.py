"""In-game AI strip (2026-12-14). User: an overlay only we see, top of the screen, that shows what the AI is doing:
song changes, jumps, inserted hooks, arriving specials it times to, and anticipation "with a target point and a line
which intersects it". v2 (same day): "a lot more informative, like the review system ... the different blend types and
the two different songs that are mixing and the waveforms ... user-friendly, text only where it needs to - for marketing".

A scrolling two-deck timeline: past on the left, the "now" line, the next seconds on the right. Songs alternate
between deck 0 and deck 1 (as a DJ's two decks); their waveforms shrink and grow through each blend. The app writes
%TEMP%/conductor_strip.txt ~10 times a second; the mod's HudElementConductorStrip draws it (module ai_strip; strip.py
is the net's game reading, used by training). Times are seconds from the write (n = the app clock at the write).

  v 2 / t <unix> / n <app clock>
  H <state> <crowd> <drums> <bass> <melody>     header: CALM / FIGHT / HORDE / BOSS, crowd level, stem levels 0..1
  X <text>                                     the next planned move, as words ("AI BLEND · 4 BARS → HORDE")
  P <a> <b> <role> <deck>                      the music's part (ROLES index) on a deck from a to b
  V <deck> <a> <step> <chars>                  waveform: one char per step from a; '.' none, '0'..'z' = 0..35
  N <deck> <a> <title>                         a song starts on this deck at a
  L <a> <b> <deck> <kind> <text>               a blend / jump / loop from a to b, landing on deck; kind song|jump|loop
  B <t>                                        bar lines ahead
  A <a> <b> <kind>                             layer on top: hit big fill riser hook stinger hot calm out
  C <t> <crowd>                                crowd level (foe_20)
  M <t> <tier> <group> <name>                  a game moment: tier 0 major 1 medium 2 minor
  E <eta> <kind>                               measured arrival (enemy tracking): first crowd bulk boss
  F <h> <kind> <p>                             the net's forecast within h s: horde boss special caught clears arrival
  R <a> <b>                                    reaction: the moment at a, the AI's answer lands at b

2026-12-18 user: "this is the bar I want to see built into the mod overlay" - the marking page's timeline (review/mark.html)
at the same fidelity, with the anticipation above. The lines below feed those lanes (drawing v3 in the mod; the v2
drawing ignores them, so the header stays "v 2"). Display only: nothing here changes what plays.
  w 3                                          the file carries the marking-page lanes
  G <t> <level>                                crowd level 0..3 (mark_data._crowd: foe_20 against its 15 s peak, eased)
  K <a> <b>                                    a boss stretch (the game's music_combat / the director says boss)
  S <a> <title>                                the song heard from a (the song name band; the planned next song too)
  U <a> <b> <role>                             the heard song's part (ROLES index), one timeline (the incoming song in a blend)
  I <a> <step> <chars>                         loudness of what is heard (both decks), same code as V
  D <t> <drums> <bass> <melody>                levels from t as heard (drums = layer x drums, bass = layer), 0..1
  O <t> <part> <how>                           drums / bass / melody turned down (how 1) or taken out (how 0) at t
  Z cpu                                        2026-12-20: the net runs on the processor (no usable graphics card)
"""
from __future__ import annotations

import collections
import math
import os
import re
import threading
import time

import numpy as np

CURRENT = None                                       # the app's Strip (the director tells it about its moves)
PATH = os.path.join(os.environ.get("TEMP", "/tmp"), "conductor_strip.txt")
PAST, AHEAD = 16.0, 24.0
WRITE_S = 0.1
WDT = 0.2                                            # waveform step (s)
ENV_DT = 0.1                                         # envelope resolution kept per song
ROLES = ("explore", "bridge", "build", "skirmish", "horde", "peak")
ROLE_WORD = {"explore": "CALM", "bridge": "BRIDGE", "build": "BUILD", "skirmish": "FIGHT", "horde": "HORDE", "peak": "PEAK"}
GROUPS = {"crowd": "big", "back": "big", "boss": "big", "grabbed": "hurt", "down": "hurt", "dead": "hurt", "thrown": "blast",
          "special new": "blast", "elites": "elites", "coming": "coming", "cleared": "cleared", "horde": "big", "beaten": "cleared"}
GROUP_I = {g: i for i, g in enumerate(("big", "hurt", "blast", "elites", "coming", "cleared", "small"))}
FORE = (("horde", ("horde 5s", "horde 10s")), ("boss", ("boss 10s", "boss 10s")), ("special", ("special 5s", "special 10s")),
        ("caught", ("caught 5s", "caught 10s")), ("clears", ("clears 5s", "clears 5s")), ("arrival", ("arrival 5s", "arrival 10s")))
ETAS = (("first", "eta_1"), ("crowd", "eta_5"), ("bulk", "eta_bulk"), ("boss", "mon_eta"))
RECIPE = {"gen": "AI BLEND", "melfirst": "MELODY FIRST", "rhyfirst": "RHYTHM FIRST", "drumbridge": "DRUM BRIDGE",
          "basscarry": "BASS CARRY", "hookover": "HOOK OVER", "breakdown": "BREAKDOWN"}
CH = "0123456789abcdefghijklmnopqrstuvwxyz"


def accent_kind(move: str) -> tuple[str, float] | None:
    """(kind, seconds it lasts) of a reflex / net move text, or None for one that isn't a layer."""
    if not move:                          # a moment the net didn't answer (reflex logs it with no move)
        return None
    m = move.lower()
    for key, kind, dur in (("stinger", "stinger", 3.0), ("hook", "hook", 4.0), ("riser", "riser", 2.5), ("fill", "fill", 1.5),
                           ("big hit", "big", 1.2), ("hit", "hit", 0.6), ("drums out", "out", 4.0), ("thins", "out", 4.0)):
        if key in m:
            return kind, dur
    if "insert" in m or "bar hot" in m or "bar build" in m or "bar breakdown" in m:
        hot = any(r in m for r in (" hot", "skirmish", "horde", "peak"))
        bars = 2 if " 2 bar" in m else 1
        return ("hot" if hot else "calm"), 2.2 * bars
    return None


def blend_name(cue: dict) -> tuple[str, float]:
    """Words for a blend and how long it runs (s), from the player's cue."""
    r = cue.get("route") or {}
    st = str(r.get("style") or cue.get("style") or "")
    dur = float(r.get("dur") or cue.get("fade") or 2.0)
    m = re.match(r"(gen|melfirst|rhyfirst|drumbridge|basscarry|hookover|breakdown)(\d+)", st)
    if m:
        name = f"{RECIPE[m.group(1)]} · {m.group(2)} BARS"
    elif st == "xfade":
        name = "CROSSFADE"
    elif st == "cut":
        name = "CUT ON THE BEAT"
    else:
        name = "BLEND"
    if cue.get("layer"):
        name = "LAYERED " + name
    return name, max(0.3, min(dur, 20.0))


class Strip:
    def __init__(self):
        self.hist = collections.deque(maxlen=600)        # (t, path, pos, deck) what played, every 0.1 s
        self.marks = collections.deque(maxlen=40)        # (t, kind)
        self.blends = collections.deque(maxlen=20)       # (t, dur, deck_to, kind, text, old_path, old_pos, old_deck)
        self.accents = collections.deque(maxlen=40)      # (a, b, kind)
        self.crowd = collections.deque(maxlen=200)       # (t, foe_20)
        self.links = collections.deque(maxlen=20)        # (moment t, land t)
        self.decided = None                              # (t, kind) of the last planned move
        self.cue = None                                  # the last committed cue (player log)
        self.lv = {"drums": 1.0, "layer": 1.0, "melody": 1.0}
        self.deck = 0
        self._prev = None                                # (t, path, pos)
        self._last_write = self._last_sample = -1e9
        self._keys: dict = {}
        self._env: dict = {}
        self._titles: dict = {}
        self._linked = -1e9
        self._moments: list = []
        # marking-page lanes (2026-12-18)
        self.glv = collections.deque(maxlen=240)         # (t, crowd level 0..3)
        self._cv = 0.0                                   # the eased crowd level
        self._ct = None                                  # its last update
        self.boss = collections.deque(maxlen=8)          # [a, b] boss stretches (b None while on)
        self.lvh = collections.deque(maxlen=120)         # (t, drums, bass, melody) as heard, from t
        self.lvh.append((-1e9, 1.0, 1.0, 1.0))
        self.parts_out = collections.deque(maxlen=30)    # (t, part, how) turned down (1) / taken out (0)
        self._low = {"drums": False, "bass": False, "melody": False}
        self.on = True                                   # the game's HUD switch (app.py turns it off until the mod says on)

    def set_on(self, flag: bool) -> None:
        """Off: every entry point returns at once and what was gathered is dropped (no HUD work at all)."""
        flag = bool(flag)
        if flag == self.on:
            return
        self.on = flag
        if not flag:
            for d in (self.hist, self.marks, self.blends, self.accents, self.crowd, self.links, self.glv, self.boss,
                      self.parts_out):
                d.clear()
            self._moments = []
            self.decided = self.cue = self._prev = None

    # ── what happened (called from the app, the player's action log and the director) ──
    def on_act(self, op: str, kw: dict) -> None:
        if not self.on:
            return
        now = time.monotonic()
        if op in self.lv:
            self.lv[op] = float(kw.get("level", 1.0))
            self._levels(now, float(kw.get("seconds") or 0.0))
        elif op == "stinger":
            self.accent(now, now + 1.0, "stinger", 3.0)
        elif op == "commit":
            self.cue = kw.get("cue") or {}

    def _levels(self, now: float, seconds: float) -> None:
        """drums / bass / melody as heard (mark_data._music_side): the new level is reached when its ramp ends; a part
        is 'turned down' / 'taken out' when it first drops to half or less (back in at 0.8)."""
        lv = self.lv
        eff = {"drums": lv["layer"] * lv["drums"], "bass": lv["layer"], "melody": lv["melody"]}
        self.lvh.append((now + max(0.0, seconds), eff["drums"], eff["bass"], eff["melody"]))
        for k, v in eff.items():
            if v <= 0.5 and not self._low[k]:
                self._low[k] = True
                self.parts_out.append((now, k, 0 if v <= 0.15 else 1))
            elif v >= 0.8:
                self._low[k] = False

    def _crowd_level(self, now: float, foe: float) -> None:
        """Crowd level 0..3 as the marking page draws it (mark_data._crowd): enemies within 20 m against their rolling
        15 s peak (never below 8), 12+ near = full; falls in ~0.5 s, builds over ~4 s."""
        dt = 0.0 if self._ct is None else min(1.0, max(0.0, now - self._ct))
        self._ct = now
        pk = max([8.0] + [v for t, v in self.crowd if now - t <= 15.0])
        tgt = max(min(1.0, max(0.0, (foe / pk - 0.3) / 0.2)), min(1.0, max(0.0, (foe - 6.0) / 6.0)))
        v = self._cv
        v = max(tgt, v - 1.7 * dt) if tgt < v else min(tgt, v + 0.25 * dt)
        self._cv = v
        self.glv.append((now, 3.0 * v))

    def accent(self, now: float, at: float, kind: str, dur: float) -> None:
        if any(k == kind and abs(a - at) < 1.5 for a, _, k in self.accents):
            return                                       # the same one heard twice (net log + player log)
        self.accents.append((at, at + dur, kind))
        self._link(now, at)

    def move(self, now: float, kind: str) -> None:
        """The director decided a move (song change / jump); the player commits it later."""
        if not self.on:
            return
        self.decided = (now, kind)

    def moment_log(self, now: float, move: str, delay: float) -> None:
        if not self.on:
            return
        k = accent_kind(move)
        if k:
            self.accent(now, now + max(0.0, float(delay or 0.0)), *k)

    def _link(self, now: float, land: float) -> None:
        recent = [t for t, _, _ in self._moments if now - 6.0 <= t <= now and t > self._linked]
        if recent:
            self._linked = recent[-1]
            self.links.append((recent[-1], land))

    # ── songs: structure, loudness, names ──
    def _key(self, path):
        if path not in self._keys:
            try:
                from .analysis import cache_key
                self._keys[path] = cache_key(path)
            except Exception:
                self._keys[path] = None
        return self._keys[path]

    def _struct(self, path):
        k = self._key(path)
        if k is None:
            return None
        try:
            from .nn import gpu_routes as GR
            return GR.struct().get(k)
        except Exception:
            return None

    def _role(self, path, pos) -> int:
        st = self._struct(path)
        if st is None:
            return 0
        for s0, s1, r, _ in st["sec"]:
            if s0 <= pos + 0.05 < s1:
                return ROLES.index(r) if r in ROLES else 0
        return 0

    def _title(self, path) -> str:
        if path not in self._titles:
            st = self._struct(path)
            t = (st or {}).get("title") or os.path.splitext(os.path.basename(path))[0]
            self._titles[path] = " ".join(str(t).split())[:48]
        return self._titles[path]

    def _envelope(self, path):
        """Loudness every ENV_DT s, 0..1 (None while it is worked out, from the player's decoded copy, off the clock)."""
        e = self._env.get(path)
        if e is None or (isinstance(e, float) and time.monotonic() > e):
            self._env[path] = False

            def work():
                try:
                    from . import routes
                    y = routes._AUDIO.get(path)                  # the player's copy only: never decode here
                    if y is None:
                        self._env[path] = time.monotonic() + 3.0  # not decoded yet: look again later
                        return
                    n = int(routes.SR * ENV_DT)
                    k = len(y) // n
                    r = np.concatenate([np.sqrt(np.mean(np.square(y[a * n:min(k, a + 256) * n].reshape(min(k, a + 256) - a, n, -1)),
                                                axis=(1, 2)) + 1e-9) for a in range(0, k, 256)])
                    db = 20 * np.log10(r)
                    lo_, top = float(np.percentile(db, 15)), float(np.percentile(db, 99))   # the song's own range fills the lane
                    self._env[path] = np.clip(0.08 + 0.92 * (db - lo_) / max(6.0, top - lo_), 0.04, 1.0).astype(np.float32)
                except Exception:
                    self._env[path] = np.zeros(0, np.float32)
            threading.Thread(target=work, daemon=True).start()
            return None
        return e if isinstance(e, np.ndarray) else None

    def _level(self, path, pos) -> float:
        e = self._envelope(path)
        if e is None or not len(e):
            return 0.35
        i = int(pos / ENV_DT)
        return float(e[i]) if 0 <= i < len(e) else 0.0

    # ── each app tick ──
    def tick(self, now: float, player, director, params: dict, reflex=None) -> None:
        if not self.on:
            return
        if reflex is not None:
            self._moments = list(getattr(getattr(reflex, "m", None), "hist", []) or [])
        if now - self._last_sample >= 0.1:
            self._last_sample = now
            self._sample(now, player, params, director)
        if now - self._last_write >= WRITE_S:
            self._last_write = now
            self._write(now, player, director, params)

    def _sample(self, now, player, params, director=None) -> None:
        c = player.clock() if hasattr(player, "clock") else None
        if c is not None:
            path, pos = c["track"].path, c["pos"]
            if self._prev is not None:
                t0, p0, pos0 = self._prev
                moved = abs(pos - (pos0 + (now - t0))) > 0.6
                if path != p0 or moved:
                    kind = "song" if path != p0 else ("loop" if c["loop"] else "jump")
                    cue = self.cue or {}
                    text, dur = blend_name(cue) if kind == "song" else (("LOOP", 0.5) if kind == "loop" else blend_name(cue))
                    if kind == "jump":
                        text = "JUMP → " + ROLE_WORD.get(ROLES[self._role(path, pos)], "")
                    old = self.deck
                    if kind == "song":
                        self.deck ^= 1
                    self.marks.append((now, kind))
                    self.blends.append((now, dur if kind != "loop" else 0.0, self.deck, kind, text, p0, pos0 + (now - t0), old))
                    if kind != "loop":
                        self._link_move(now)
                    self.cue = None
            self._prev = (now, path, pos)
            self.hist.append((now, path, pos, self.deck))
            self._envelope(path)
        f = params.get("foe_20")
        if isinstance(f, (int, float)) and (not self.crowd or now - self.crowd[-1][0] >= 0.2):
            self.crowd.append((now, float(f)))
            self._crowd_level(now, float(f))
        gs = getattr(director, "gs", None)
        boss = getattr(director, "state", None) == "boss" or (
            getattr(gs, "states", None) is not None and gs.states.get("music_combat") == "boss")
        if boss and (not self.boss or self.boss[-1][1] is not None):
            self.boss.append([now, None])
        elif not boss and self.boss and self.boss[-1][1] is None:
            self.boss[-1][1] = now

    def _link_move(self, now) -> None:
        if self.decided is not None:
            self._link(self.decided[0], now)
            self.decided = None

    # ── the file ──
    def _ahead(self, player):
        """What the next AHEAD s hold: [(x0, x1, path, pos0, deck)] runs, bar lines, the planned blend."""
        c = player.clock() if hasattr(player, "clock") else None
        if c is None:
            return [], [], None
        runs, bars = [], []
        path, pos = c["track"].path, c["pos"]
        sw = c.get("switch")
        pend = getattr(player, "_pending", None)
        end = AHEAD if sw is None else min(AHEAD, max(0.0, sw))
        self._walk(path, pos, 0.0, end, c["loop"], runs, bars, self.deck)
        plan = None
        if sw is not None and pend is not None and sw < AHEAD:
            cue = pend[0]
            tr = getattr(cue, "track", None)
            if tr is not None:
                same = tr.path == path
                cj = {k: getattr(cue, k, None) for k in ("style", "fade", "layer", "route")}
                text, dur = blend_name(cj)
                start = float(getattr(cue, "start", 0.0) or 0.0)
                to = self.deck if same else self.deck ^ 1
                if same:
                    text = "JUMP → " + ROLE_WORD.get(ROLES[self._role(tr.path, start)], "")
                else:                                    # the outgoing song plays on under the blend
                    self._walk(path, pos + sw, max(0.0, sw), min(AHEAD, sw + dur), c["loop"], runs, [], self.deck, fade=(sw, dur, -1))
                self._walk(tr.path, start, max(0.0, sw), AHEAD, None, runs, bars, to, fade=None if same else (sw, dur, 1))
                plan = (max(0.0, sw), dur if not same else 0.6, to, "jump" if same else "song", text,
                        ROLE_WORD.get(ROLES[self._role(tr.path, start)], ""))
        return runs, bars, plan

    def _walk(self, path, pos, x0, x1, loop, out, bars, deck, fade=None) -> None:
        st = self._struct(path)
        if st is None:
            out.append((x0, x1, path, pos, deck, fade))
            return
        x, guard = x0, 0
        while x < x1 - 0.05 and guard < 40:
            guard += 1
            stop = pos + (x1 - x)
            if loop and loop[0] <= pos < loop[1]:
                stop = min(stop, loop[1])
            nxt = next((s0 for s0, _, _, _ in st["sec"] if pos + 0.05 < s0 < stop), stop)
            out.append((x, x + (nxt - pos), path, pos, deck, fade))
            for d in st["db"]:
                if pos <= d < nxt:
                    bars.append(x + (d - pos))
            x += nxt - pos
            pos = nxt
            if loop and pos >= loop[1] - 0.01:
                pos = loop[0]
            elif pos >= st["len"] - 0.05:
                break

    @staticmethod
    def _gain(fade, x) -> float:
        if fade is None:
            return 1.0
        s, d, sign = fade
        u = min(1.0, max(0.0, (x - s) / max(d, 0.1)))
        g = math.sin(u * math.pi / 2) if sign > 0 else math.cos(u * math.pi / 2)
        return 0.15 + 0.85 * math.sqrt(g)                 # drawn: still readable mid-blend

    def _lanes(self, now, lo, r, ahead, plan, wave, lvl, base, n_w) -> list:
        """The marking page's lanes (see the module notes: w G K S U I D O)."""
        out = ["w 3"]
        # one loudness line for what is heard: both decks together
        s = "".join("." if wave[0][i] == " " and wave[1][i] == " " else CH[int(round(max(lvl[0][i], lvl[1][i]) * 35))]
                    for i in range(n_w))
        if s.strip("."):
            out.append(f"I {base - now:.3f} {WDT} {s}")
        # the heard song's parts and names, one timeline: past from what played, then what comes (incoming in a blend)
        runs, songs = [], []
        for t, p, pos, dk in self.hist:
            if t < lo - 1:
                continue
            role = self._role(p, pos)
            if not songs or songs[-1][1] != p:
                songs.append((t - now, p))
            if runs and runs[-1][2] == role and runs[-1][3] == p and t - runs[-1][1] < 0.5:
                runs[-1][1] = t
            else:
                runs.append([t, t, role, p])
        for a, b, role, p in runs:
            out.append(f"U {r(a - now)} {r(min(b + 0.1, now) - now)} {role}")
        for x0, x1, p, pos, dk, fade in ahead:
            if fade is None or fade[2] > 0:
                out.append(f"U {r(x0)} {r(x1)} {self._role(p, pos)}")
                if not songs or songs[-1][1] != p:
                    songs.append((x0, p))
        for x, p in songs:
            out.append(f"S {r(x)} {self._title(p)}")
        out += [f"G {r(t - now)} {v:.2f}" for t, v in self.glv if t >= lo]
        for a, b in self.boss:
            if b is None or b >= lo:
                out.append(f"K {r(a - now)} {r((now if b is None else b) - now)}")
        # drums / bass / melody: the level in force at the left edge, then every change (future ramps end ahead)
        lv = list(self.lvh)
        first = max([i for i, x in enumerate(lv) if x[0] <= lo] or [0])
        for t, d, b_, m in lv[first:]:
            out.append(f"D {r(max(t, lo) - now)} {d:.2f} {b_:.2f} {m:.2f}")
        out += [f"O {r(t - now)} {k} {how}" for t, k, how in self.parts_out if t >= lo]
        return out

    def _write(self, now, player, director, params) -> None:
        r = lambda v: f"{v:.2f}"
        L = ["v 2", f"t {time.time():.1f}", f"n {now:.3f}"]
        lo = now - PAST
        # waveform bins sit on fixed app-clock times (not on the write), so a bar never shifts between writes
        base = math.floor((now - PAST) / WDT) * WDT
        n_w = int((PAST + AHEAD) / WDT) + 2
        wave = [[" "] * n_w, [" "] * n_w]
        lvl = [[0.0] * n_w, [0.0] * n_w]
        centres = lambda a, b: [(base + (i + 0.5) * WDT - now, i) for i in range(max(0, int((now + a - base) / WDT) - 1),
                                                                               min(n_w, int((now + b - base) / WDT) + 2))
                                if a <= base + (i + 0.5) * WDT - now < b]

        def put(deck, x, v):
            i = int((now + x - base) / WDT)
            if 0 <= i < n_w:
                lvl[deck][i] = max(lvl[deck][i], v)
                wave[deck][i] = "x"
        # what played: each sample on its deck; parts as runs
        runs, titles = [], []
        last = None
        for t, p, pos, dk in self.hist:
            if t < lo - 1:
                continue
            role = self._role(p, pos)
            put(dk, t - now, self._level(p, pos))
            if last is None or last[1] != p or last[3] != dk:
                titles.append((dk, t - now, p))
            if runs and runs[-1][2] == role and runs[-1][3] == dk and t - runs[-1][1] < 0.5:
                runs[-1][1] = t
            else:
                runs.append([t, t, role, dk])
            last = (t, p, pos, dk)
        # outgoing songs fading out under past blends
        for t, dur, dk, kind, text, op, opos, odk in self.blends:
            if kind == "song" and t + dur >= lo:
                for xc, _ in centres(t - now, min(t + dur, now) - now):
                    x = xc + now - t
                    g = 0.15 + 0.85 * math.sqrt(math.cos(min(1.0, x / max(dur, 0.1)) * math.pi / 2))
                    put(odk, xc, self._level(op, opos + x) * g)
                runs.append([t, min(now, t + dur), self._role(op, opos), odk])
        for a, b, role, dk in runs:
            L.append(f"P {r(a - now)} {r(min(b + 0.1, now) - now)} {role} {dk}")
        # what comes
        ahead, bars, plan = self._ahead(player)
        for x0, x1, p, pos, dk, fade in ahead:
            L.append(f"P {r(x0)} {r(x1)} {self._role(p, pos)} {dk}")
            for xc, _ in centres(x0, x1):
                put(dk, xc, self._level(p, pos + (xc - x0)) * self._gain(fade, xc))
            if fade is None or fade[2] > 0:
                if not titles or titles[-1][2] != p or titles[-1][0] != dk:
                    titles.append((dk, x0, p))
        for dk in (0, 1):
            s = "".join("." if wave[dk][i] == " " else CH[int(round(lvl[dk][i] * 35))] for i in range(n_w))
            if s.strip("."):
                L.append(f"V {dk} {base - now:.3f} {WDT} {s}")
        L += self._lanes(now, lo, r, ahead, plan, wave, lvl, base, n_w)
        seen = set()
        for dk, x, p in titles:
            if (dk, p) not in seen or x > 0:
                seen.add((dk, p))
                L.append(f"N {dk} {r(x)} {self._title(p)}")
        L += [f"B {r(x)}" for x in bars[:48]]
        for t, dur, dk, kind, text, *_ in self.blends:
            if t + max(dur, 0.5) >= lo:
                L.append(f"L {r(t - now)} {r(t + max(dur, 0.5) - now)} {dk} {kind} {text}")
        if plan is not None:
            L.append(f"L {r(plan[0])} {r(plan[0] + max(plan[1], 0.5))} {plan[2]} {plan[3]} {plan[4]}")
            L.append(f"X {plan[4]}" + (f" → {plan[5]}" if plan[3] == "song" and plan[5] else "") + f" IN {plan[0]:.0f}s")
        elif self.decided and now - self.decided[0] < 20:
            L.append("X PREPARING A " + ("SONG CHANGE" if self.decided[1] == "song" else "JUMP"))
        L += [f"A {r(a - now)} {r(b - now)} {k}" for a, b, k in self.accents if b >= lo]
        L += [f"C {r(t - now)} {v:.0f}" for t, v in self.crowd if t >= lo]
        for t, name, tier in self._moments:
            if t >= lo:
                ti = {"major": 0, "medium": 1}.get(tier, 2)
                L.append(f"M {r(t - now)} {ti} {GROUP_I[GROUPS.get(name, 'small')]} {name.replace(' ', '_')}")
        for kind, name in ETAS:
            v = params.get(name)
            if isinstance(v, (int, float)) and 0 < v < AHEAD:
                L.append(f"E {r(v)} {kind}")
        sight = getattr(director, "sight", None)
        if sight is not None and getattr(sight, "out", None):
            for kind, (n5, n10) in FORE:
                try:
                    p5, p10 = sight.chance(n5), sight.chance(n10)
                except Exception:
                    continue
                h5 = 10 if "10" in n5 else 5
                if p5 >= 0.25:
                    L.append(f"F {h5} {kind} {p5:.2f}")
                elif n5 != n10 and p10 >= 0.25:
                    L.append(f"F 10 {kind} {p10:.2f}")
        L += [f"R {r(a - now)} {r(b - now)}" for a, b in self.links if b >= lo]
        f20 = params.get("foe_20") or 0
        st = getattr(director, "state", None)
        word = "BOSS" if st == "boss" else "HORDE" if f20 >= 15 else "FIGHT" if f20 >= 6 else "ENEMIES NEAR" if f20 >= 1 else "CALM"
        L.append(f"H {word.replace(' ', '_')} {f20:.0f} {self.lv['drums']:.2f} {self.lv['layer']:.2f} {self.lv['melody']:.2f}")
        if getattr(director, "cpu_why", None):
            L.append("Z cpu")
        try:
            tmp = PATH + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write("\n".join(L) + "\n")
            os.replace(tmp, PATH)
        except OSError:
            pass


def hook_player(player, strip: Strip) -> None:
    """Every input to the player passes its action log: the strip hears it there too."""
    orig = player._act

    def _act(op, **kw):
        orig(op, **kw)
        try:
            strip.on_act(op, kw)
        except Exception:
            pass
    player._act = _act
