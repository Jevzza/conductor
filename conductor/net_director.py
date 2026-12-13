"""Live Conductor net (plan M3, 2026-12-10). Opt-in: config "net_director": true, or CONDUCTOR_NET=1.

In a mission the Conductor net chooses the music, exactly as in the shadow replay (nn/shadow.py): every 2 s it sees
the last 10 s of the game (past only) and what is playing, renders its candidate moves on the GPU, and when its
move-now output clears its threshold (8 s cooldown, or the song runs out) it plays its best-scored move. Its stem
head rides the stems (drums + bass level, top level) every 2 s.

Everything else - hub, loading, no enemy telemetry, the first song of a mission, any error - is the StateDirector,
which keeps running underneath (its state label is one of the net's inputs, as in training; its cues are dropped
while the net is in charge). Three errors in a mission hand the music back to the StateDirector for good.

The net's moves become the live player's own Cues: jump points / own build-ups as seam jumps, song changes with the
live join styles (routes._join via cue.route), stem remixes and stem gains as layer / melody levels.
Decisions are logged to cache/net_live.jsonl.
"""
from __future__ import annotations

import json
import os
import random
import time
import traceback

import numpy as np

from .director import Cue

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(HERE, "cache", "net_live.jsonl")
TRACE = os.environ.get("CONDUCTOR_TRACE")                # optional: every decision tick (watch page)
_OWN = {"_rode", "_room", "_misfit", "_boss", "_db", "_ride", "_to_bar", "inner", "gs", "player", "rows", "_net", "_last_row", "_last_dec", "_last_move", "_busy_until",
        "_song", "_sched", "errors", "said", "_since", "_key_track", "_rng", "net_active", "_n", "_t0", "_was_mission"}


def _presence(gs):
    from .moments import _presence as P
    return P(gs.states, gs.params)


class NetDirector:
    EVERY = 2.0
    KEEP_S = 40.0                                   # rows kept (the strip needs 10 s past)
    KEEP_SAY = False                                # standalone mode: what it's thinking, without a trace file (.said)

    def __init__(self, lib, ratings=None):
        from .states import StateDirector
        self.inner = StateDirector(lib, ratings=ratings)
        self.gs, self.player = None, None
        self.rows, self._sched = [], []
        self._net = None
        self._last_row = self._last_dec = self._last_move = -1e9
        self._busy_until = 0.0
        self._song = (None, 0.0)
        self.errors, self._n = 0, 0
        self._key_track = None
        self._boss = False
        self._rode = self._room = None                         # the last stem ride / why it was held open (watch page)
        self.said = None                                       # the last decision (traced, or KEEP_SAY)
        self._misfit = None                                    # since when the song has had nothing for the fight
        self._recent = []                                      # song keys played, oldest first
        self._rng = random.Random(0)
        self.net_active = False
        self._was_mission = False
        self._t0 = None

    # everything the app reads or sets on a director goes to the StateDirector underneath
    def __getattr__(self, n):
        inner = self.__dict__.get("inner")
        if inner is None:
            raise AttributeError(n)
        return getattr(inner, n)

    def __setattr__(self, n, v):
        if n in _OWN:
            object.__setattr__(self, n, v)
        else:
            setattr(self.inner, n, v)

    # ── the game, as the recordings have it (moments.replay rows) ─────────────────────────────────────────────
    def _row(self, now, position):
        gs = self.gs
        g = gs.params.get
        tr = self.player.now_playing() if self.player is not None else None
        tr = tr or self.inner.track
        from .states import state_of
        it = gs.intent(now)
        self.rows.append({"t": now, "game": state_of(it), "dir": self.inner.state, "track": tr, "pos": position,
                          "key": self._key(tr), "p": _presence(gs), "pe": _presence(gs),
                          "foe20": float(g("foe_20", 0) or 0), "eta5": float(g("eta_5", 99) or 99),
                          "kills": float(g("kills_5s", 0) or 0), "inten": float(g("player_attack_intensity", 0) or 0),
                          "tens": float(g("tension", 0) or 0), "combat": gs.states.get("music_combat"),
                          "obj": gs.states.get("music_objective"), "rest": False})
        while self.rows and self.rows[0]["t"] < now - self.KEEP_S:
            self.rows.pop(0)

    def _key(self, tr):
        if tr is None:
            return None
        from .nn import gpu_render as G
        return G.key_for(tr.path) or G.key_for(tr.title)

    def _keys(self):
        """{song key: Track} of the library playing now (rebuilt when the playlist changes)."""
        lib = self.inner.lib
        from .nn import song_prep
        st = song_prep.stamp()                                 # songs processed since: some have their own data now
        if self._key_track is None or self._key_track[0] is not lib or self._key_track[2] != st:
            from .nn import gpu_render as G
            mp = {}
            for t in lib.tracks:
                k = G.key_for(t.path) or G.key_for(t.title)
                if k:
                    mp.setdefault(k, t)
            self._key_track = (lib, mp, st)
        return self._key_track[1]

    def _track(self, key):
        return self._keys().get(key)

    def _in_mission(self):
        gs = self.gs
        return (gs is not None and gs.states.get("music_game_state") == "mission"
                and gs.states.get("music_zone") != "hub"                    # the hub says "mission" too
                and isinstance(gs.params.get("foe_20"), (int, float)))

    # ── hooks for standalone mode (standalone_net.py); in the game they change nothing ──
    def _inner_tick(self, intent, now, position):
        return self.inner.tick(intent, now, position)

    def _ask(self, m, cands):
        """(which candidates are on offer, whether one of them must be played now); None = all of them."""
        return None, False

    # ── tick ───────────────────────────────────────────────────────────────────────────────────────────────
    def tick(self, intent, now, position):
        cue_inner = self._inner_tick(intent, now, position)
        mission = self._in_mission() and self.errors < 3 and self.player is not None
        if not mission:
            if self.net_active:
                self._hand_back()
            self._was_mission = False
            self.rows.clear()
            return cue_inner
        if not self._was_mission:                         # mission start: the StateDirector picks the first song
            self._was_mission, self._t0 = True, now
        if now - self._last_row >= 0.2 - 1e-6:
            self._last_row = now
            self._row(now, position)
        boss = intent == "boss" or self.gs.states.get("music_combat") == "boss"
        if boss and not self._boss and self.net_active and hasattr(self.player, "open_levels"):
            from .nn import gpu_routes as GR               # 2026-12-12: a melody-out build ran on for 9 s under a fresh boss
            if GR.BOSS and self.player.open_levels():
                self._sched, self._busy_until = [], now
                self._last_dec = -1e9                      # and the way to a peak is decided now
        self._boss = boss
        self._apply_sched(now)
        # the net takes over once it has 10 s of game and a song it knows is playing
        if not self.net_active:
            if now - self._t0 < 10.5 or position is None or self.rows[-1]["key"] is None:
                return cue_inner
            from .nn import conductor_net as CN
            if self.rows[-1]["key"] not in CN._meta():     # known by name only (too short, or still being processed): the net
                return cue_inner                           # would sit there without a single move
            try:
                self._load()
            except Exception:
                self._fail("load")
                return cue_inner
            self.net_active = True
            self._song = (self.rows[-1]["key"], now)
            print("♪ Conductor net: in charge of this mission's music", flush=True)
        if now - self._last_dec < self.EVERY or position is None:
            return None
        self._last_dec = now
        try:
            # 2026-12-11 (G2): while a move is pending or blending, keep riding the stems - only new moves wait
            return self._decide(now, position, stems_only=now < self._busy_until)
        except Exception:
            self._fail("decide")
            return None

    def _fail(self, where):
        self.errors += 1
        print(f"Conductor net {where} failed ({self.errors}/3):\n" + traceback.format_exc(limit=3), flush=True)
        if self.errors >= 3:
            self._hand_back()

    def _hand_back(self):
        """StateDirector in charge again: it learns what is actually playing; the stems go back to full."""
        self.net_active = False
        self._sched = []
        self._ride = None
        try:
            if hasattr(self.player, "schedule_levels"):     # a half-played stem move must not mute after the hand-back
                with self.player._lock:
                    self.player._levels = None
            L = self.inner.legacy
            tr = self.player.now_playing() if self.player is not None else None
            if tr is not None:
                L.track = tr
            if hasattr(self.player, "set_melody"):
                self.player.set_melody(1.0, 1.0)
                self.player.set_layer(1.0, 1.0)
            if hasattr(self.player, "set_drums"):
                self.player.set_drums(1.0, 1.0)
        except Exception:
            pass
        self._release()
        print("♪ Conductor net: music handed back to the state director", flush=True)

    def _load(self):
        if self._net is not None:
            return
        import torch
        from .nn import shadow as SH, selftrain as ST
        from .nn.decisions import TMAX, TICK
        from .nn import conductor_net as CN
        net, mu, sd, theta, cooldown = SH._load_net()
        past = torch.ones(TMAX, mu.shape[0], device="cuda")
        past[int(CN.DEC / TICK) + 1:, :18] = 0.0
        cal = torch.tensor(ST._calib()).cuda()
        self._net = (net, mu, sd, theta, cooldown, past, cal)

    def _release(self):
        if self._net is None:
            return
        self._net = None
        try:
            from .nn.gpu import release
            release()
        except Exception:
            pass

    # ── one decision (nn/shadow.py run(), live) ─────────────────────────────────────────────────────────────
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
        from .nn.decisions import TMAX, _action
        net, mu, sd, theta, cooldown, past, cal = self._net
        m = self._moment(now, position)
        if m is None:
            return None
        meta = CN._meta()
        keys = list(self._keys())                              # only songs in the playlist
        if m["key"] not in self._recent[-1:]:                  # 2026-12-12 user: it went back to a song 2 songs later -
            self._recent = [k for k in self._recent if k != m["key"]] + [m["key"]]   # never one of the last 10
        old = set(self._recent[-min(10, len(keys) // 2):])
        cands = CN.candidates(m, 5, self._rng, pool=[k for k in keys if k not in old] or keys)
        A = len(cands)
        with torch.no_grad():
            P = G.render_batch([c[1] for c in cands], 30.5, chunk=32)
            H = G.features_batch(P, TMAX)
            del P
            H[..., :5] = H[..., :5] * cal[:, 0] + cal[:, 1]
            live = torch.arange(TMAX, device="cuda") < m["T"]
            H[..., 5] = live.float()
            H[..., :5] *= live[None, :, None].float()
            act = torch.tensor(np.stack([_action(c[2], c[3], "", TMAX) for c in cands])).cuda()
            game = torch.tensor(m["game"]).cuda()[None].expand(A, -1, -1)
            x = torch.cat([game, act, H], -1)
            if mu.shape[0] > x.shape[-1]:                  # net trained with the song event map (nn/event_feats.py)
                from .nn import event_feats as EF
                x = torch.cat([x, EF.ticks([c[1] for c in cands], TMAX, ncol=mu.shape[0] - x.shape[-1]).float() / 255.0], -1)
            mk = live[None].expand(A, -1)
            ex = [CN.due_feat(m)] if net.ne_ > 5 else []
            e = torch.tensor(np.array([CN.match(m["key"], c[5]) + ex for c in cands], np.float32)).cuda()
            if net.has_stems:
                sc, ml, sg = net(((x - mu) / sd) * mk[..., None] * past, mk, e, stems=True)
            else:
                sc, ml = net(((x - mu) / sd) * mk[..., None] * past, mk, e, both=True)
                sg = None
        sc, go = sc.float().cpu().numpy(), float(ml[0])
        tr = None
        # shown as what it plays: the "punch in" / "echo out" slots hold AI blends too (2026-12-12)
        _kd = lambda c: "AI blend" if GR.SEAMLESS and c[6] in CN.SONG_CHANGE and "[" in c[0] and \
            GR.is_lead(c[0].split("[", 1)[1]) else c[6]
        _nm = lambda c: _kd(c) + c[0][len(c[6]):] if c[0].startswith(c[6]) else c[0]
        if TRACE or self.KEEP_SAY:                         # 2026-12-11: every decision, for the watch page
            o = np.argsort(-sc[1:])[:6] + 1
            tr = {"t": round(now, 2), "wall": round(time.time(), 2), "go": round(go, 3), "theta": round(float(theta), 3),
                  "cool": round(max(0.0, cooldown - (now - self._last_move)), 1), "stems_only": bool(stems_only),
                  "song_s": round(m["song_s"], 1), "pos": round(position, 1), "n": A, "fight": bool(GR.FIGHT and CN.fight_on(m)),
                  "stay": round(float(sc[0]), 3),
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
        elif self._sched:
            self._cut_short(m, now)
        need = CN.misfit(m)                                # 2026-12-12 user: an all-calm song in a fight may be left
        self._misfit = (self._misfit if self._misfit is not None else now) if need == "hot" else None
        if stems_only:
            _tr(out="stems only")
            return None
        # 2026-12-11 (G6): a song has played its length + leeway (in-song jumps reset its position, not its time):
        # change now, as the song running out does - only song changes are on the table
        overdue = CN.song_due(m) >= CN.SONG_LEEWAY
        ending = m["pdec"] > meta[m["key"]]["len"] - GR.END_S or overdue
        gate_open = CN.may_change(m)
        # 2026-12-12 user: "it's not moving to the boss music or peak part of a song when the boss shows up"
        to_peak = GR.BOSS and CN.needs_peak(m) and now - self._last_move >= 4.0
        # the net gets 6 s to leave it on its own; then it goes to a song that has an intense part
        to_fit = self._misfit is not None and now - self._misfit >= 6.0 and now - self._last_move >= 4.0 and \
            any(c[6] in CN.SONG_CHANGE and c[5] and GR.parts(c[5], True) for c in cands)
        mask, must = self._ask(m, cands)
        if not ((go > theta and now - self._last_move >= cooldown) or ending or to_peak or to_fit or must):
            _tr(out="hold" if go <= theta else "cooldown", gate=bool(gate_open), ending=bool(ending))
            return None
        is_change = np.isin([c[6] for c in cands], list(CN.SONG_CHANGE))
        sc = np.where(is_change & np.array([c[0].endswith("stays)") for c in cands]), -1e9, sc)   # no blend: not on offer
        if not gate_open:
            sc = np.where(is_change, -1e9, sc)
        elif overdue or to_fit:
            sc = np.where(is_change, sc, -1e9)
        if GR.BOSS and CN.boss_now(m):                     # a boss: no stem drops (G8), and only moves to a peak
            sc = np.where([c[6] in ("keep", "stem remix") or to_peak and c[0].endswith("stays)") for c in cands], -1e9, sc)
        if mask is not None:
            only = np.where(mask, sc, -1e9)
            if only[1:].max() > -1e8:
                sc = only
            elif must or not ending:                       # nothing that fits can be built right now
                _tr(out="hold", gate=bool(gate_open), ending=bool(ending))
                return None
        k = int(np.argmax(sc[1:])) + 1
        name = cands[k][0]
        if name.endswith("stays)"):
            _tr(out="stay picked", gate=bool(gate_open), ending=bool(ending))
            return None
        cue = self._cue(cands[k], m, now, position)
        to_song = cands[k][5] if cands[k][6] in CN.SONG_CHANGE else None
        _tr(rule="overdue" if overdue else "ending" if ending else None if go > theta and now - self._last_move >= cooldown
            else "peak" if to_peak else "asked" if must else "fit", song=meta[to_song]["title"] if to_song in meta else None,
            out="MOVE", pick=_nm(cands[k])[:120], kind=_kd(cands[k]), gate=bool(gate_open), ending=bool(ending), overdue=bool(overdue),
            cue=cue.describe()[:160] if cue is not None and cue.action != "layer" else "stem remix")
        self._n += 1
        rec = {"t": round(now, 1), "move": name, "kind": cands[k][6], "move_now": round(go, 2), "theta": round(theta, 2),
               "gate_open": bool(gate_open), "ending": bool(ending), "song_s": round(m["song_s"], 1),
               "pos": round(position, 1), "cue": cue.describe() if cue is not None and cue.action != "layer" else None}
        try:
            with open(LOG, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        except OSError:
            pass
        print(f"♪ net: {_nm(cands[k])}" + (" (song ran out)" if ending and not go > theta else ""), flush=True)
        self._last_move = now                            # every move starts the cooldown (as the shadow replay)
        return cue

    # ── the net's move -> the live player's Cue ─────────────────────────────────────────────────────────────
    def _cue(self, c, m, now, position):
        from .nn import conductor_net as CN, gpu_routes as GR
        name, segs, route, seams, ct, kb, label = c[:7]
        DEC = CN.DEC
        cur_tr = self._track(m["key"])
        npre = len(m["pre"])
        if label == "stem remix":                          # a stem move on the playing song: its gain curves
            g = (segs[npre].get("gains") or {})
            ts = sorted({p[0] for v in g.values() for p in v if DEC - 1 <= p[0] <= DEC + 40})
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
                        pts.append((m["pdec"] + (t_a - DEC),) + lv + (max(0.03, min(0.4, t - t_a)),))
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
            return None
        if cur_tr is None:
            return None
        a0 = segs[npre] if len(segs) > npre else None              # A as it was, up to the switch
        tj = float(a0["t1"]) if a0 is not None and a0["key"] == m["key"] and a0["t1"] < 1e3 else float(ct)
        delay = max(0.0, tj - DEC)
        at = position + delay
        if a0 is not None and a0["key"] == m["key"] and a0["t1"] < 1e3:
            # 2026-12-11: switch at A's song time as the net planned it (on its grid), not now + delay - the player
            # position runs a block ahead of the decision, which put seams ~100 ms off the beat (G5)
            at = float(a0["at"]) + (tj - float(a0["t0"])) * float(a0.get("rate", 1.0))
        ai = GR.SEAMLESS and "[" in name and GR.is_lead(name.split("[", 1)[1])   # an AI blend, whatever slot it's in
        if not ai and (label in ("jump point", "own build/bridge") or (kb == m["key"] and not label.startswith("in-song "))):
            nxt = next((s for s in segs[npre + 1:] if s["t0"] >= tj - 1e-3 and s["key"] == m["key"]), None)
            if nxt is None:
                return None
            self._busy_until = now + delay + 1.0
            fade = float(nxt.get("fade_in") or 0.3) if GR.SEAMLESS and label == "jump point" else 0.3   # as trained
            return Cue(cur_tr, float(nxt["at"]), fade, delay, "net:" + label.replace(" ", "_"), at=at,
                       curve="linear", style="seam")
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
        if used == "cut":
            return Cue(tr_b, max(0.0, start), 0.1, delay, "net:" + label.replace(" ", "_"), at=at, style="punch")
        r = {"style": used, "dur": float(dur), "lead": bool(lead), "fallback": "blend"} if 0.5 <= dur <= 20 else None
        return Cue(tr_b, max(0.0, start), min(4.0, max(0.5, dur)), delay, "net:" + label.replace(" ", "_"), at=at,
                   style="blend", route=r)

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

    def _cut_short(self, m, now):
        """A stem move is running and the song drops what was left of it: everything back on the next bar."""
        from .nn import stem_room as SR
        left = self._busy_until - now
        if not SR.ON or left < 1.0 or not hasattr(self.player, "open_levels"):
            return
        lv = self._levels_now()
        if min(lv) < 0.7 and SR.clash(m["key"], m["pdec"], min(3.0, left), lv) == "hole" and self.player.open_levels():
            self._room = "hole"
            self._busy_until = min(self._busy_until, now + getattr(self, "_to_bar", 0.0))
            self._sched = [(self._busy_until, None)]

    def _stems(self, top, rhythm, now=None, drums=None, bass=None, at=None):
        """Stem head -> player, damped (see above). Three levers: top (melody), drums + bass (layer), and - 2026-12-12
        user: "we don't do any ducking on the drums, just the melody; another lever" - the drums alone on top of the
        layer, the way the DJ moves split them (layer = the louder of drums / bass, drums = drums / layer)."""
        pl = self.player
        if not hasattr(pl, "set_melody"):
            return
        import math
        if drums is not None and bass is not None:
            lay = max(float(drums), float(bass))
            dr = float(drums) / lay if lay > 1e-3 else 1.0
        else:
            lay, dr = float(rhythm), 1.0
        raw = [float(top), lay, dr]
        now = time.monotonic() if now is None else float(now)
        from .nn import stem_room as SR
        if SR.ON and at is not None:                       # 2026-12-12 user: not where the song ducks its own stems
            lv = self._levels_now()
            if min(lv) < 0.7 and SR.clash(at[0], at[1], 3.0, lv) == "hole":   # what's down now leaves nothing: open up
                self._room, self._ride = "hole", None
                pl.set_melody(1.0, self.BANG, ease=True)
                pl.set_layer(1.0, self.BANG, ease=True)
                if hasattr(pl, "set_drums"):
                    pl.set_drums(1.0, self.BANG, ease=True)
                self._st = {"t": now, "ema": [1.0, 1.0, 1.0], "last": now, "foe": []}
                return
            if min(raw[0], lay, lay * dr) < 0.7 and (c_ := SR.clash(at[0], at[1], 4.0, (lay * dr, lay, raw[0]))):
                raw = [1.0, 1.0, 1.0]
                self._room = c_ if c_ == "gone" else None
        st = getattr(self, "_st", None)
        if st is None or len(st["ema"]) != 3:
            st = self._st = {"t": now, "ema": list(raw), "last": -1e9, "foe": []}
        dt = max(0.0, now - st["t"])
        st["t"] = now
        k = 1.0 - math.exp(-dt / self.ST_TAU) if dt > 0 else 0.0
        for i in range(3):
            st["ema"][i] += (raw[i] - st["ema"][i]) * k
        foe = float((self.gs.params.get("foe_20", 0) if self.gs is not None else 0) or 0)
        st["foe"] = [x for x in st["foe"] if now - x[0] <= 3.0] + [(now, foe)]
        surge = foe >= 12 and foe - min(f for _, f in st["foe"]) >= 6
        if surge and getattr(self, "_ride", None) is not None:   # a ride still waiting for its bar is out of date now
            self._ride, st["last"] = None, -1e9
        cur = [getattr(pl, "_mel_target", 1.0) or 1.0, getattr(pl, "_layer_target", 1.0) or 1.0,
               getattr(pl, "_drums_target", 1.0) or 1.0]
        has_dr = hasattr(pl, "set_drums")

        def _go(vals, up, down):
            pl.set_melody(vals[0], up if vals[0] > cur[0] else down, ease=True)
            pl.set_layer(vals[1], up if vals[1] > cur[1] else down, ease=True)
            if has_dr and abs(vals[2] - cur[2]) >= 0.05:
                pl.set_drums(vals[2], up if vals[2] > cur[2] else down, ease=True)
        if surge and max(raw[i] - cur[i] for i in range(3)) >= 0.35:
            st["ema"] = [max(st["ema"][i], raw[i]) for i in range(3)]
            _go(st["ema"], self.BANG, self.BANG)
            self._rode = list(st["ema"])
            st["last"] = now
            return
        want = st["ema"]
        if now - st["last"] < self.ST_HOLD or max(abs(want[i] - cur[i]) for i in range(3)) < self.ST_DEAD:
            return
        # 2026-12-12 user: level changes follow the bar rule too - a ride starts on a bar line (a surge doesn't wait)
        want = list(want)
        self._ride = (now + getattr(self, "_to_bar", 0.0), lambda: _go(want, self.EASE_UP, self.EASE_DOWN))
        st["last"] = self._ride[0]
        self._rode = want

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
    from .tune import _libs
    files = sorted(glob.glob(os.path.join(HERE, "recordings", "darktide_*.jsonl")), key=os.path.getmtime, reverse=True)
    path = next(f for f in files if rec is None or rec in f)
    ev = M._events(path)
    span = next(s for s in M._missions(ev) if s[1] - s[0] > 120)
    lib = next(iter(_libs().values()))[0]
    d = NetDirector(lib)
    d.inner._warm_next = lambda *a: None
    d.inner._roster_maybe = lambda *a: None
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
            "cues (net)": len(net_cues), "cues (state director)": len(cues) - len(net_cues),
            "stem calls": len(pl.calls), "secs": round(time.time() - t_wall, 1), "first cues": net_cues[:8],
            "song-change joins built": joins}


def snippet(rec: str, mission: int = 0, t0: float = 0.0, minutes: float = 5.0) -> dict:
    """2026-12-10 user: the shadow replay isn't what the game plays - listen to the REAL live path.
    A recorded mission's game events -> NetDirector (as app.py drives it) -> the real LocalPlayer (no sound card),
    pulled block by block in game time. The mp3 is what the game would have played (builds are instant offline,
    so a join the live player would miss in time is heard here as built)."""
    import contextlib
    import glob
    import io
    import subprocess
    import soundfile as sf
    import numpy as np
    from . import moments as M
    from .players import LocalPlayer
    from .profile import GameState, Profile
    from .tune import _libs
    files = sorted(glob.glob(os.path.join(HERE, "recordings", "darktide_*.jsonl")))
    path = next(f for f in files if rec in f)
    ev = M._events(path)
    span = [s for s in M._missions(ev) if s[1] - s[0] > 120][mission]
    lib = next(iter(_libs().values()))[0]
    d = NetDirector(lib)
    # 2026-12-11 user: two missions of one session opened on the same song - the live app keeps its recent-song
    # memory across a session; a fresh director per snippet did not. Earlier missions' songs of this recording count.
    rpath = os.path.join(HERE, "cache", f"snippet_recent_{rec}.json")
    try:
        played = json.load(open(rpath, encoding="utf-8"))
    except (OSError, ValueError):
        played = {}
    for mk in sorted(played, key=int):
        if int(mk) < mission:
            for tp in played[mk]:
                d.inner.legacy.recent.append(tp)
    mine = []
    d.inner._warm_next = lambda *a: None
    d.inner._roster_maybe = lambda *a: None
    gs = GameState(Profile.load(os.path.join(HERE, "profiles", "darktide.json")))
    pl = LocalPlayer(stream=False, log=False)
    pl.play = lambda cue: (pl.set_layer(cue.layer if cue.layer is not None else 1.0, 0.25) if cue.action == "layer"
                           else pl.set_loop(cue.loop) if cue.action == "loop" else pl._start(cue))
    d.gs, d.player = gs, pl
    SR, step = pl.SR, 0.1
    rec_from, end = span[0] + t0, min(span[1], span[0] + t0 + minutes * 60)
    now, k, out, log, quiet, timeline = span[0] - 1.0, 0, [], [], io.StringIO(), []
    while now < end:
        while k < len(ev) and ev[k][0] <= now:
            gs.apply(ev[k][1], ev[k][0])
            k += 1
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
                                "song_s": round(now - getattr(d, "_song", (None, now))[1], 1),
                                "song_len": round(float(cur.duration), 1) if cur is not None else None})
                    pl.play(cue)
                    tp = getattr(cue.track, "path", None)
                    if tp and (not mine or mine[-1] != tp):
                        mine.append(tp)
        with pl._lock:
            b = pl._block(int(step * SR))
        if now >= rec_from:
            out.append(b)
            g = gs.params.get
            timeline.append([round(now - rec_from, 2), float(g("foe_20", 0) or 0), float(g("kills_5s", 0) or 0),
                             float(getattr(pl, "_mel_target", 1.0) or 0), float(getattr(pl, "_layer_target", 1.0) or 0),
                             int(gs.intent(now) == "boss" or gs.states.get("music_combat") == "boss")])
        now += step
    d._release()
    played[str(mission)] = mine
    json.dump(played, open(rpath, "w", encoding="utf-8"), indent=1)
    stems = sum(1 for l in quiet.getvalue().splitlines() if "MISSED" in l)
    tag = f"live_{rec}_m{mission}_{int(t0)}s"
    od = os.path.join(HERE, "review", "live_sim")
    os.makedirs(od, exist_ok=True)
    wav = os.path.join(od, tag + ".wav")
    sf.write(wav, np.concatenate(out), SR)
    mp3 = wav[:-4] + ".mp3"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-b:a", "192k", mp3], check=True)
    os.remove(wav)
    rep = {"mp3": mp3, "recording": rec, "mission": mission, "t0": t0, "minutes": minutes, "errors": d.errors,
           "missed joins": stems, "cues": log, "timeline": timeline,
           "timeline cols": ["t", "foe_20", "kills_5s", "top (melody) target", "drums+bass (layer) target", "boss"]}
    json.dump(rep, open(mp3[:-4] + ".json", "w", encoding="utf-8"), indent=1, default=float)
    try:
        from .nn import goal_check
        rep["goals"] = goal_check.check(mp3[:-4] + ".json")
    except Exception as e:
        rep["goals"] = f"goal check failed: {e}"
    return {k: v for k, v in rep.items() if k not in ("timeline", "cues")} | {"cues": len(log)}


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


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    a = sys.argv[1:]
    from .nn.gpu import job
    with job("net_director " + (a[0] if a else "test"), need_mb=2000):
        if a and a[0] == "snippet":
            print(json.dumps(snippet(a[1], int(a[2]) if len(a) > 2 else 0, float(a[3]) if len(a) > 3 else 0.0,
                                     float(a[4]) if len(a) > 4 else 5.0), indent=1, default=str))
        else:
            print(json.dumps(test(a[1] if len(a) > 1 else None), indent=1, default=str))
