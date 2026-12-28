"""Closed-loop training data: what the net itself has playing (2026-12-16).

Training moments used the music the OLD director played in each recording, with the net's own history (time since
its last move, its last layer / hit, the song's age, the songs already played) drawn at random. Live, the net's own
picks make the next situation - and it had never seen those. Here a recorded mission is played through the CURRENT
net on the real live path (net_director.snippet: NetDirector + the real player, no sound card, no mp3) and what it
had playing is saved step by step, with its true history. conductor_net.rollout_moments (CONDUCTOR_ROLLOUTS=<dir>)
builds the next round's training moments from it; the game telemetry stays the recording's.

  python -m conductor.net_director rollout <model.pt> [recording ...] [--minutes N] [--mission K] [--redo]
      -> cache/nn/rollouts/<model name>/<recording>_m<k>.pkl, one per mission (finished ones are skipped)
      default recordings: every usable one that is not held out (cache/nn/holdout.json "hold")
      the model's switches (models/<name>.env.json) are set before anything of the net is loaded

One file = one mission:
  t            game time of every 0.1 s step (the recording's clock, from 1 s before the mission)
  keys, key    song key per step (index into keys, -1 = nothing playing), as the live director reads the player
  alts, dur    every key the song goes by (file / title) and its length: the live net may know a song under another key
               than the one training has audio for; aligned() hands training the one it can render
  pos          song position per step (nan = none). In a blend: the old song up to the switch point, the new song from
               it on (the old one is still fading inside the built blend) - exactly what the live net's rows hold
  pending      a move is cued and waits for its switch point (the live director takes no decision here)
  busy_left    seconds until the running move / blend is over (the live net may only add a layer meanwhile)
  net          the net is in charge (before: the calm start - a calm part of a random song - or a song playing on)
  dirs, dir    the music-state label per step (state_label.py; the net's "director" input)
  song_t       when the playing song started, as the net counts it (nan before the net is in charge)
  last_move    time of its last music / remix move (-1e9 = none yet), last_accent: of its last layer / insert / hit
  moves        [(t, "song" | "jump" | "remix", text)], accents [(t, name, what, seconds to it)]
  decisions    [(t, a blend was running)], starts [(t, key)] song starts of the session so far (earlier missions too)

The self-training rounds (nn/rounds.py, 2026-12-19) add options; without them nothing above changes:
  --out DIR        write there instead (a round's own folder), with the richer trace below and index<worker>.json
  --missions FILE  JSON [[recording file name, mission index as net_director.snippet counts them, t0, t1], ...]
  --strict         a finished file is reused only if it was made by this very model file (sha1), these switches, this
                   seed and this length (by name alone a retrained net silently got its old rollouts)
  --worker NAME    two processes can share one folder (their own recent-song and index files)
  --seed N         the director's dice for this rollout (net_director.snippet(seed=N))
  --generated TEXT 2026-12-22: an extra replay made only to have more training data. The text is written into every file and
                   its index row; training marks each decision from it `generated` and counts them apart (the game events are
                   the recording's, the music and what the net did over it never happened in a real match)
Richer trace (--out or --strict):
  dec2         one entry per decision, taken BEFORE the net decides (the step columns are read after the tick, so at
               a step where it just moved they already hold that move): {t, running, ok (a moment could be built),
               last_move, last_accent, busy_left, song_t, levels (drums, bass, melody), state (the director's own
               state_fields(now), the fields training builds the state inputs and the moves from), live {key, pdec,
               song_s, T, npre}, game (one decision in 20: its game strip up to the decision, to check that training
               rebuilds the same inputs)}
  lv_d, lv_b, lv_m   drums / bass / melody level per step (as the player has them)
  model_sha, seed, minutes, t0, t1
"""
from __future__ import annotations

import collections
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.join(HERE, "cache", "nn", "rollouts")
VERSION = 1
NONE = -1e9
_ENV_READERS = ("conductor.nn.conductor_net", "conductor.nn.gpu_routes", "conductor.nn.tiers", "conductor.nn.feedback",
                "conductor.players", "conductor.routes", "conductor.states", "conductor.moments",
                "conductor.nn.mission_end", "conductor.nn.state_in")


def tag_of(model: str) -> str:
    return os.path.splitext(os.path.basename(model))[0]


def apply_env(model: str) -> dict:
    """The switches this net was trained with (its .env.json), set before the modules that read them are loaded."""
    late = [m for m in _ENV_READERS if m in sys.modules]
    if late:
        raise RuntimeError(f"rollout: {late} loaded before the model's switches were set - run it as its own process")
    model = model if os.path.isabs(model) else os.path.join(HERE, model)
    if not os.path.exists(model):
        raise FileNotFoundError(model)
    env = {}
    side = os.path.splitext(model)[0] + ".env.json"
    if os.path.exists(side):
        env = {k: str(v) for k, v in json.load(open(side, encoding="utf-8")).items()}
    env["CONDUCTOR_MODEL"] = model
    os.environ.pop("CONDUCTOR_TRACE", None)                   # no decision trace file from a rollout
    os.environ.update(env)
    return env


def missions(recordings=None):
    """[(recording file name, mission index, rows)] as training numbers them (selftrain.missions)."""
    from . import selftrain as ST
    hold = set()
    hf = os.path.join(HERE, "cache", "nn", "holdout.json")
    if not recordings and os.path.exists(hf):
        hold = set(json.load(open(hf))["hold"])
    out, kth = [], {}
    for name, rows in ST.missions(None):
        k = kth.get(name, 0)
        kth[name] = k + 1
        if name in hold or (recordings and not any(r in name for r in recordings)):
            continue
        out.append((name, k, rows))
    return out


def path_of(d: str, name: str, k: int) -> str:
    return os.path.join(d, f"{name[:-6] if name.endswith('.jsonl') else name}_m{k}.pkl")


class _Trace:
    """Called every 0.1 s step of the replay, after the director's tick and before the player's next block."""

    def __init__(self, session, rich: bool = False):
        self.session = session                                # song starts / recent songs of the earlier missions
        self.rich = rich                                      # the rounds' trace: the state before every decision
        self.dec2 = []
        self.cols = collections.defaultdict(list)
        self.keys, self._kid, self._ktr = [], {}, {}
        self.alts, self.dur = {}, {}
        self.dirs, self._did = [], {}
        self.moves, self.accents, self.decisions = [], [], []
        self.d = None
        self._lm = NONE

    def _first(self, d):
        self.d = d
        d._starts = list(self.session.get("starts") or [])
        d._recent = list(self.session.get("recent") or [])
        mom = d._moment
        if self.rich:
            d._keep_state = True                              # bookkeeping only: state_fields() also for a net without state inputs

        def _moment(now, position):
            self.decisions.append((float(now), bool(now < d._busy_until)))
            if not self.rich:
                return mom(now, position)
            snap = self._before(d, now)                       # _decide calls this first: nothing has changed yet
            m = mom(now, position)
            snap["ok"] = m is not None
            if m is not None:
                snap["live"] = {"key": m["key"], "pdec": float(m["pdec"]), "song_s": float(m["song_s"]), "T": int(m["T"]),
                                "npre": len(m["pre"])}
                if len(self.dec2) % 20 == 0:
                    snap["game"] = np.asarray(m["game"])[:26].astype(np.float16)
            self.dec2.append(snap)
            return m
        object.__setattr__(d, "_moment", _moment)             # (the director hands unknown names to the one underneath)
        if d.soft is not None:
            pn = d.soft.play_net

            def _play_net(name, t_):
                r = pn(name, t_)
                if r is not None:
                    self.accents.append((float(t_), name, r[0], float(r[1])))
                return r
            d.soft.play_net = _play_net

    @staticmethod
    def _before(d, now) -> dict:
        """The director's state as a decision at `now` meets it (a pure read)."""
        snap = {"t": float(now), "running": bool(now < d._busy_until), "last_move": float(d._last_move),
                "last_accent": float(d._last_accent), "busy_left": max(0.0, float(d._busy_until) - float(now)),
                "song_t": float(d._song[1]) if d._song[0] is not None else None,
                "levels": tuple(float(v) for v in d._levels_now())}
        try:
            snap["state"] = d.state_fields(now)
        except Exception as e:                                # counted by the reader (rounds.Run.moments), never guessed
            snap["state"], snap["state_err"] = None, f"{type(e).__name__}: {e}"[:200]
        return snap

    def __call__(self, now, d, pl, cue):
        from .. import net_director as ND
        if self.d is None:
            self._first(d)
        tr, c = pl.now_playing(), self.cols
        key = None
        if tr is not None:
            if tr.path not in self._ktr:
                from . import gpu_render as G
                k_ = self._ktr[tr.path] = ND._known_key(tr)
                if k_ is not None:
                    self.alts[k_] = [k for k in (G.key_for(tr.path), G.key_for(tr.title)) if k]
                    self.dur[k_] = float(tr.duration)
            key = self._ktr[tr.path]
        if key is not None and key not in self._kid:
            self._kid[key] = len(self.keys)
            self.keys.append(key)
        pos = pl.position()
        st = d.state
        if st not in self._did:
            self._did[st] = len(self.dirs)
            self.dirs.append(st)
        on = bool(d.net_active)
        c["t"].append(float(now))
        c["key"].append(self._kid[key] if key is not None else -1)
        c["pos"].append(np.nan if pos is None else float(pos))
        c["pending"].append(bool(pl.busy()))
        c["busy_left"].append(max(0.0, float(d._busy_until) - now) if on else 0.0)
        c["net"].append(on)
        c["dir"].append(self._did[st])
        c["song_t"].append(float(d._song[1]) if on and d._song[0] is not None else np.nan)
        c["last_move"].append(float(d._last_move))
        c["last_accent"].append(float(d._last_accent))
        if self.rich:
            lv = d._levels_now()
            c["lv_d"].append(float(lv[0]))
            c["lv_b"].append(float(lv[1]))
            c["lv_m"].append(float(lv[2]))
        if d._last_move != self._lm:                          # a move of its own: a cue = music, none = a remix move
            self._lm = d._last_move
            if cue is not None and getattr(cue, "action", None) not in ("layer", "loop") and cue.track is not None:
                kind = "jump" if tr is not None and cue.track.path == tr.path else "song"
                self.moves.append((float(now), kind, cue.describe()[:140]))
            else:
                self.moves.append((float(now), "remix", ""))

    def data(self) -> dict:
        c = self.cols
        typ = {"t": np.float64, "key": np.int16, "pos": np.float64, "pending": bool, "busy_left": np.float32, "net": bool,
               "dir": np.int16, "song_t": np.float64, "last_move": np.float64, "last_accent": np.float64}
        out = {k: np.asarray(c[k], typ[k]) for k in typ}
        d = self.d
        out.update(keys=self.keys, alts=self.alts, dur=self.dur, dirs=self.dirs, moves=self.moves, accents=self.accents, decisions=self.decisions,
                   starts=[(float(t_), k) for t_, k in (getattr(d, "_starts", []) if d is not None else [])],
                   recent=list(getattr(d, "_recent", []) if d is not None else []))
        if self.rich:
            out.update(dec2=self.dec2, **{k: np.asarray(c[k], np.float16) for k in ("lv_d", "lv_b", "lv_m")})
        return out


def sha1_of(path: str) -> str:
    import hashlib
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _write_json(path: str, obj) -> None:
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=str)
    os.replace(path + ".tmp", path)


def reusable(old: dict, sha: str, env: dict, seed, minutes) -> bool:
    """--strict: a finished rollout file counts only for the very same net file, switches, dice and length."""
    bare = lambda e: {k: v for k, v in (e or {}).items() if k != "CONDUCTOR_MODEL"}   # (its path differs between PCs; the sha is the net)
    return bool(old.get("v") == VERSION and old.get("model_sha") == sha and bare(old.get("env")) == bare(env)
                and old.get("seed") == seed and "dec2" in old
                and (old.get("complete") if not minutes else old.get("minutes") == minutes))


def rollout(model: str, recordings=None, minutes: float | None = None, mission: int | None = None, redo: bool = False,
            env: dict | None = None, out_dir: str | None = None, missions_at=None, strict: bool = False, worker: str = "",
            seed: int | None = None, generated: str = "") -> dict:
    """Every mission of the recordings through this net on the live path -> cache/nn/rollouts/<model name>/.
    The rounds' options (module text): out_dir, missions_at = [(recording, mission index, t0, t1)], strict, worker, seed."""
    from .. import net_director as ND
    tag = tag_of(model)
    if out_dir is not None or missions_at is not None or strict or worker or seed is not None or generated:
        return _rollout_x(model, minutes, redo, env, out_dir, missions_at, recordings, strict, worker, seed, generated)
    od = os.path.join(ROOT, tag)
    os.makedirs(od, exist_ok=True)
    ND._NET_RECENT = os.path.join(od, "_net_recent.json")     # the game's own recent-song memory stays untouched
    todo = missions(recordings)
    rep = {"model": tag, "dir": od, "missions": [], "mission min": 0.0, "secs": 0.0}
    session, last = {}, None
    for name, k, rows in todo:
        if name != last:
            session, last = {}, name
        out = path_of(od, name, k)
        if os.path.exists(out) and not redo:
            old = pickle.load(open(out, "rb"))
            if old.get("v") == VERSION and old.get("complete"):
                session = {"starts": old["starts"], "recent": old["recent"]}
                continue
        if mission is not None and k != mission:
            continue
        if os.path.exists(ND._NET_RECENT):
            os.remove(ND._NET_RECENT)
        tr, t0 = _Trace(session), time.time()
        r = ND.snippet(name[:-6] if name.endswith(".jsonl") else name, k, 0.0, minutes if minutes else 1e6, audio=False,
                       trace=tr, recent=os.path.join(od, f"_first_songs_{name}.json"))
        d = tr.data()
        if not len(d["t"]) or abs(d["t"][0] - rows[0]["t"]) > 0.5:
            raise RuntimeError(f"rollout: {name} mission {k} starts at {d['t'][0] if len(d['t']) else None}, "
                               f"its training rows at {rows[0]['t']} - not the same mission")
        d.update(v=VERSION, model=tag, recording=name, mission=k, env=env or {}, errors=r["errors"],
                 missed_joins=r["missed joins"], complete=bool(d["t"][-1] >= rows[-1]["t"] - 1.0), secs=round(time.time() - t0, 1))
        with open(out + ".tmp", "wb") as fh:
            pickle.dump(d, fh, protocol=4)
        os.replace(out + ".tmp", out)
        session = {"starts": d["starts"], "recent": d["recent"]}
        mins = (d["t"][-1] - d["t"][0]) / 60.0
        rep["missions"].append({"file": os.path.basename(out), "mission min": round(float(mins), 1), "secs": d["secs"],
                                "moves": dict(collections.Counter(m[1] for m in d["moves"])), "layers / hits": len(d["accents"]),
                                "songs": len(d["keys"]), "errors": d["errors"], "complete": d["complete"]})
        rep["mission min"] += float(mins)
        rep["secs"] += d["secs"]
        print(f"rollout {tag}: {os.path.basename(out)} {mins:.1f} min in {d['secs']:.0f} s", file=sys.stderr, flush=True)
    rep["mission min"] = round(rep["mission min"], 1)
    rep["mission min per min"] = round(rep["mission min"] / max(rep["secs"] / 60.0, 1e-6), 1) if rep["secs"] else None
    return rep


def rich_ok(d: dict) -> bool:
    return all(k in d for k in ("dec2", "model_sha", "t0", "t1", "secs"))


def _row(d: dict, out: str, list_end: float) -> dict:
    """The index row of one finished rollout file."""
    return {"file": os.path.basename(out), "recording": d["recording"], "mission": d["mission"], "t0": d["t0"], "t1": d["t1"],
            "complete": d["complete"], "model_sha": d["model_sha"], "seed": d.get("seed"), "minutes": d.get("minutes"),
            "mission min": round(float((d["t"][-1] - d["t"][0]) / 60.0), 1), "secs": d["secs"], "decisions": len(d["dec2"]),
            "no state": sum(1 for s_ in d["dec2"] if s_.get("state") is None),
            "moves": dict(collections.Counter(m[1] for m in d["moves"])), "layers / hits": len(d["accents"]),
            "songs": len(d["keys"]), "errors": d["errors"], "list end": list_end,
            **({"generated": d["generated"]} if d.get("generated") else {})}


def _cap_card() -> None:
    """REPLAYS_CARD_MB (more_replays): the most this worker's tensors and cache may hold on the card. 2026-12-22: a decision
    needs 0.8 GB, but the cache grew to 2.3 GB a worker and six of them ran a 12 GB card out of memory. At the cap the
    cache is reused instead; the results do not depend on it."""
    mb = int(os.environ.get("REPLAYS_CARD_MB") or 0)
    if mb:
        import torch
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(min(1.0, mb * 2 ** 20 / torch.cuda.get_device_properties(0).total_memory))


def _end_with_parent() -> None:
    """2026-12-22: a player started by more_replays ends when that is gone (a hard kill on Windows leaves its children running)."""
    pid = int(os.environ.get("REPLAYS_PARENT_PID", "0") or 0)
    if not pid:
        return
    import threading
    import psutil

    def watch():
        while psutil.pid_exists(pid):
            time.sleep(5)
        print("the driver is gone: this player ends", file=sys.stderr, flush=True)
        os._exit(4)
    threading.Thread(target=watch, daemon=True).start()


def _rollout_x(model, minutes, redo, env, out_dir, missions_at, recordings, strict, worker, seed, generated="") -> dict:
    """The rounds' rollout: explicit missions (numbered as net_director.snippet numbers them, checked by start time),
    its own folder, the state before every decision, strict reuse, an index file after every mission."""
    from .. import net_director as ND
    tag = tag_of(model)
    path = model if os.path.isabs(model) else os.path.join(HERE, model)
    _end_with_parent()
    _cap_card()
    sha = sha1_of(path)
    od = os.path.abspath(out_dir) if out_dir is not None else os.path.join(ROOT, tag)
    os.makedirs(od, exist_ok=True)
    ND._NET_RECENT = os.path.join(od, f"_net_recent{('_' + worker) if worker else ''}.json")
    if missions_at is None:
        missions_at = [(n, k, float(rows[0]["t"]), float(rows[-1]["t"])) for n, k, rows in missions(recordings)]
    ipath = os.path.join(od, f"index{('_' + worker) if worker else ''}.json")
    try:
        idx = json.load(open(ipath, encoding="utf-8"))
    except (OSError, ValueError):
        idx = {}
    rep = {"model": tag, "model_sha": sha, "dir": od, "missions": [], "skipped": 0, "mission min": 0.0, "secs": 0.0}
    session, last, fresh = {}, None, False
    for name, k, t0, t1 in missions_at:
        name, k = str(name), int(k)
        if name != last:
            session, last, fresh = {}, name, True
        out = path_of(od, name, k)
        if os.path.exists(out) and not redo:
            old = pickle.load(open(out, "rb"))
            if reusable(old, sha, env, seed, minutes) if strict else (old.get("v") == VERSION and old.get("complete")):
                session, fresh = {"starts": old["starts"], "recent": old["recent"]}, False
                rep["skipped"] += 1
                if rich_ok(old):                              # stopped between the file and its index row: the row is written now
                    idx[os.path.basename(out)] = _row(old, out, float(t1))
                    _write_json(ipath, idx)
                continue
        first = os.path.join(od, f"_first_songs_{name}.json")
        if fresh and os.path.exists(first):                   # no earlier mission of this recording is kept: the opening
            os.remove(first)                                  # songs of an older attempt must not steer this one
        fresh = False
        for f in (ND._NET_RECENT,):
            if os.path.exists(f):
                os.remove(f)
        tr, w0 = _Trace(session, rich=True), time.time()
        r = ND.snippet(name[:-6] if name.endswith(".jsonl") else name, k, 0.0, minutes if minutes else 1e6, audio=False,
                       trace=tr, recent=first, **({} if seed is None else {"seed": int(seed)}))
        d = tr.data()
        if not len(d["t"]) or abs(d["t"][0] - float(t0)) > 0.5:
            raise RuntimeError(f"rollout: {name} mission {k} starts at {d['t'][0] if len(d['t']) else None}, "
                               f"the round's list says {t0} - not the same mission")
        # complete = it ran to the end of the mission as this net's switches cut it (never with a length limit)
        d.update(v=VERSION, model=tag, model_sha=sha, seed=seed, minutes=minutes or None, recording=name, mission=k,
                 env=env or {}, errors=r["errors"], missed_joins=r["missed joins"], t0=float(d["t"][0]), t1=float(d["t"][-1]),
                 complete=bool(not minutes and d["t"][-1] >= float(r["span"][1]) - 0.25), secs=round(time.time() - w0, 1),
                 **({"generated": generated} if generated else {}))
        with open(out + ".tmp", "wb") as fh:
            pickle.dump(d, fh, protocol=4)
        os.replace(out + ".tmp", out)
        session = {"starts": d["starts"], "recent": d["recent"]}
        row = _row(d, out, float(t1))
        mins = (d["t"][-1] - d["t"][0]) / 60.0
        idx[row["file"]] = row
        _write_json(ipath, idx)
        rep["missions"].append(row)
        rep["mission min"] += float(mins)
        rep["secs"] += d["secs"]
        print(f"rollout {tag}: {os.path.basename(out)} {mins:.1f} min in {d['secs']:.0f} s", file=sys.stderr, flush=True)
    rep["mission min"] = round(rep["mission min"], 1)
    rep["mission min per min"] = round(rep["mission min"] / max(rep["secs"] / 60.0, 1e-6), 1) if rep["secs"] else None
    return rep


# ── reading them back (conductor_net.rollout_moments) ──────────────────────────────────────────────────────────
def index(d: str) -> dict:
    """{recording file name: [(t0, t1, path)]} of the rounds' rollouts in a folder, by the times INSIDE the files' index
    (a mission is found by when it starts, never by its number: training drops the hub stretches and counts on)."""
    rows = {}
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.startswith("index") and f.endswith(".json"):
            try:
                rows.update(json.load(open(os.path.join(d, f), encoding="utf-8")))
            except ValueError:
                pass
    out = {}
    for (name, k), p in sorted(files(d).items()):
        r = rows.get(os.path.basename(p))
        if r is None:
            ro = pickle.load(open(p, "rb"))
            r = {"t0": float(ro["t"][0]), "t1": float(ro["t"][-1])}
        out.setdefault(name, []).append((float(r["t0"]), float(r["t1"]), p))
    return {n: sorted(v) for n, v in out.items()}


def find(ix: dict, name: str, t0: float, tol: float = 1.0):
    """The rollout file of the mission of `name` whose first step is within tol of t0 (None = there is none)."""
    best = min(ix.get(name, []), key=lambda r: abs(r[0] - t0), default=None)
    return best[2] if best is not None and abs(best[0] - t0) <= tol else None


def state(m: dict, ro: dict, al: dict, i: int, snap: dict) -> dict:
    """history(), but with what the net had BEFORE it decided (snap = the dec2 entry of this decision): the time since
    its last move / hit and the running move are the ones it met, and the director's own state fields (levels, running
    moves, hits, how young the mission is: state_in.fields) are copied onto the moment as they were."""
    t = float(al["t"][i])
    m = history(m, ro, al, i)
    m["since_move"] = float(snap["t"]) - float(snap["last_move"])
    m["since_accent"] = float(snap["t"]) - float(snap["last_accent"])
    m["blend_left"] = float(snap["busy_left"])
    if (snap.get("live") or {}).get("song_s") is not None:
        m["song_s"] = float(snap["live"]["song_s"])
    if snap.get("state"):
        m.update(snap["state"])
    # songs started before this decision (a start AT it is the decision's own answer); no decision while a switch waits
    m["plays"] = dict(collections.Counter(al["km"].get(k, k) for ts, k in ro["starts"] if t - 3600.0 < ts < float(snap["t"])))
    m["pending"] = False
    m["busy"], m["busy_left"] = bool(snap["running"]), float(snap["busy_left"])
    m["levels"] = tuple(snap["levels"])
    m["dec_t"] = float(snap["t"])
    return m


def files(d: str) -> dict:
    """{(recording file name, mission index): path} of the rollouts in a folder."""
    out = {}
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.endswith(".pkl") and not f.startswith("_") and "_m" in f:
            name, k = f[:-4].rsplit("_m", 1)
            if k.isdigit():
                out[(name + ".jsonl", int(k))] = os.path.join(d, f)
    return out


def key_map(ro: dict, meta: dict | None) -> dict:
    """{the rollout's song key: the key training has that song's audio under} (itself when there is no other)."""
    out = {}
    for k, alts in (ro.get("alts") or {}).items():
        if meta is None or k in meta:
            continue
        d = (ro.get("dur") or {}).get(k)
        out[k] = next((x for x in alts if x in meta and (d is None or abs(meta[x]["len"] - d) < 1.0)), k)
    return out


def aligned(ro: dict, rows: list, meta: dict | None = None) -> dict:
    """The rollout on the recording's own rows (every 0.2 s): one value per row; ok = the rollout covers that row."""
    km = key_map(ro, meta)
    names = [km.get(k, k) for k in ro["keys"]]
    ts = np.array([q["t"] for q in rows], np.float64)
    j = np.clip(np.searchsorted(ro["t"], ts), 1, len(ro["t"]) - 1)
    j = np.where(np.abs(ro["t"][j - 1] - ts) <= np.abs(ro["t"][j] - ts), j - 1, j)
    ok = np.abs(ro["t"][j] - ts) < 0.06
    kid, pos = ro["key"][j], ro["pos"][j]
    has = ok & (kid >= 0) & np.isfinite(pos)
    from .loops import stretches
    key_ = [names[int(kid[i])] if has[i] else None for i in range(len(rows))]
    pos_ = [float(pos[i]) if has[i] else None for i in range(len(rows))]
    return {"t": ts, "ok": ok, "km": km, "key": key_, "pos": pos_, "stretch": stretches(ts, key_, pos_),
            "dir": [ro["dirs"][int(x)] for x in ro["dir"][j]],
            **{c: ro[c][j] for c in ("pending", "busy_left", "net", "song_t", "last_move", "last_accent")}}


def history(m: dict, ro: dict, al: dict, i: int) -> dict:
    """The moment at row i with the net's TRUE history at that time (as net_director._decide fills it in live)."""
    t = float(al["t"][i])
    if np.isfinite(al["song_t"][i]):
        m["song_s"] = max(0.0, t - float(al["song_t"][i]))
    m["since_move"] = t - float(al["last_move"][i])
    m["since_accent"] = t - float(al["last_accent"][i])
    m["stretch_s"] = float(al["stretch"][i])
    m["plays"] = dict(collections.Counter(al["km"].get(k, k) for ts, k in ro["starts"] if t - 3600.0 < ts <= t))
    m["blend_left"], m["pending"], m["ro"] = float(al["busy_left"][i]), bool(al["pending"][i]), True
    return m


def main(a: list) -> dict:
    opt = {"--minutes": None, "--mission": None, "--out": None, "--missions": None, "--worker": None, "--seed": None,
           "--generated": None}
    redo, strict, rest, i = False, False, [], 0
    while i < len(a):
        if a[i] in opt:
            opt[a[i]] = a[i + 1]
            i += 2
        elif a[i] == "--redo":
            redo, i = True, i + 1
        elif a[i] == "--strict":
            strict, i = True, i + 1
        else:
            rest.append(a[i])
            i += 1
    if not rest:
        raise SystemExit(__doc__)
    env = apply_env(rest[0])
    if strict or any(opt[k] is not None for k in ("--out", "--missions", "--worker", "--seed", "--generated")):
        at = None
        if opt["--missions"] is not None:
            at = [tuple(x) for x in json.load(open(opt["--missions"], encoding="utf-8"))]
        return rollout(rest[0], rest[1:] or None, float(opt["--minutes"]) if opt["--minutes"] else None, None, redo, env,
                       out_dir=opt["--out"], missions_at=at, strict=strict, worker=opt["--worker"] or "",
                       seed=int(opt["--seed"]) if opt["--seed"] is not None else None, generated=opt["--generated"] or "")
    return rollout(rest[0], rest[1:] or None, float(opt["--minutes"]) if opt["--minutes"] else None,
                   int(opt["--mission"]) if opt["--mission"] is not None else None, redo, env)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from .gpu import job
    with job("rollout", need_mb=2000):
        print(json.dumps(main(sys.argv[1:]), indent=1, default=str))
