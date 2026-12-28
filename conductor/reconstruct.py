"""Rebuild what you heard in game from the logs alone - no recording (2026-12-08).

User: "if we're logging everything ... we should be able to faithfully reconstruct the audio". The live player
(players.LocalPlayer) logs every input it gets - each switch with its FINAL cue and whether its blend was built in
time, every layer / melody / trim / tone / scoop / loop / stinger / volume move - stamped with the output sample it
takes effect at, plus each audio block's size and RMS. This module runs the SAME player code offline (no sound card),
feeds it those actions at those samples, block by block, and checks its own output RMS against the logged RMS of
every block: a match proves the rebuild is what was heard.

  python -m conductor.reconstruct list               sessions on disk
  python -m conductor.reconstruct rebuild [stamp]    windows around every switch -> review/ingame_recon/<stamp>/
  python -m conductor.reconstruct selftest           drive a sound-card-less player, rebuild it, compare (no audio out)
"""
from __future__ import annotations

import contextlib
import glob
import io
import json
import os
import sys
import time
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SESS = os.path.join(HERE, "cache", "live", "sessions")
OUTD = os.path.join(HERE, "review", "ingame_recon")
PRE, POST = 8.0, 12.0


def sessions() -> list[str]:
    return sorted(os.path.basename(p)[:-len(".actions.jsonl")] for p in glob.glob(os.path.join(SESS, "*.actions.jsonl")))


def load(stamp: str, folder: str = SESS):
    acts = [json.loads(l) for l in open(os.path.join(folder, stamp + ".actions.jsonl"), encoding="utf-8") if l.strip()]
    bp = os.path.join(folder, stamp + ".blocks.bin")
    blocks = np.fromfile(bp, dtype=[("n", "<u4"), ("rms", "<f4")]) if os.path.exists(bp) else np.zeros(0)
    return acts, blocks


_TRACKS: dict = {}


def track(path: str):
    """The Track object for a song file (analysis from the cache, same as the live app)."""
    if path in _TRACKS:
        return _TRACKS[path]
    from .library import Library
    import ntpath
    from . import pathmap
    folder = pathmap.local((ntpath if "\\" in path else os.path).dirname(path))         # a log made on another computer too
    lib = Library.build(folder, os.path.join(HERE, "cache"), progress=lambda m: None,
                        backfill=False, cached_only=True)
    for t in lib.tracks:
        _TRACKS[t.path] = t
        if ntpath.basename(t.path) == ntpath.basename(path):      # (two folders there may be one here)
            _TRACKS.setdefault(path, t)
    if path not in _TRACKS:
        raise KeyError(f"no analysed track for {path}")
    return _TRACKS[path]


def _cue(d: dict):
    from .cue import Cue
    tup = lambda v: tuple(v) if isinstance(v, list) else v
    return Cue(track(d["track"]), d["start"], d["fade"], d["delay"], d["reason"], action=d.get("action") or "play",
               loop=tup(d.get("loop")), at=d.get("at"), curve=d.get("curve") or "power", style=d.get("style") or "punch",
               fade_in=d.get("fade_in"), ring=bool(d.get("ring")), layer=d.get("layer"), bridge=tup(d.get("bridge")),
               sync=tup(d.get("sync")), route=d.get("route"))


def _apply(g, rec) -> dict | None:
    """Replay one logged action on the ghost player. Returns switch info for a commit."""
    op = rec["op"]
    if op == "init":
        g._acc_fixed = not rec.get("acc_level")           # ... from before 2026-12-23: hits at a fixed loudness
        g._raw_stems = not rec.get("stem_level")          # logs from before 2026-12-13: stems without the song's level
    if op in ("init", "volume"):
        g._volume = rec.get("volume", rec.get("value"))
    elif op == "rest_release":
        v = rec["value"]
        g._rest_release = tuple(v) if isinstance(v, list) else v
    elif op == "trim":
        g.set_trim(rec["target"], rec["seconds"])
    elif op == "tone":
        g.set_tone(rec["wet"], rec["seconds"])
    elif op == "scoop":
        g.set_scoop(rec["depth"], rec["seconds"])
    elif op == "melody":
        g.set_melody(rec["level"], rec["seconds"], ease=bool(rec.get("ease")))
    elif op == "layer":
        g.set_layer(rec["level"], rec["seconds"], ease=bool(rec.get("ease")))
    elif op == "drums":                                  # 2026-12-11: DJ moves + the drums ride (was not rebuilt)
        g.set_drums(rec["level"], rec["seconds"], ease=bool(rec.get("ease")))
    elif op == "loop":
        g.set_loop(tuple(rec["loop"]) if rec["loop"] else None, rec["xfade"])
    elif op == "stinger":
        g.stinger(rec["path"], rec["duck"], rec["gain"], bar=rec.get("bar", False))
    elif op == "accent":
        g.accent(rec["shots"], rec["pts"], rec["cut"])
    elif op == "commit":
        cue = _cue(rec["cue"])
        data = g._decode(cue.track.path)
        g._rhythm_for(cue.track)
        while len(g._cache) > 2 * g._cache_size:
            g._cache.popitem(last=False)
        built = g._route_data(cue, data, stretch=rec.get("stretch"), force=True) if rec.get("built") else None
        with g._lock:
            g._commit(cue, data, built)
        cur = g._current
        lead = 0
        if g._pending is not None and cur is not None:
            lead = max(0, g._pending[2] - cur.pos)
        return {"lead": lead, "cue": rec["cue"], "built": rec.get("built"), "wall": rec.get("wall")}
    return None


def rebuild(stamp: str, folder: str = SESS, out_dir: str | None = None, write: bool = True) -> dict:
    """Run the session again offline. Writes a window (PRE s before .. POST s after) around every switch and
    reports how closely every block's RMS matches the live one."""
    from .players import LocalPlayer
    import soundfile as sf
    acts, blocks = load(stamp, folder)
    g = LocalPlayer(stream=False, log=False)
    plan = deque(bool(a["has"]) for a in acts if a["op"] == "deck_rhythm")
    if plan:                                          # sessions from 2026-12-08 on log whether each deck had its stems
        g._rhythm_plan = plan
    SR = g.SR
    out_dir = out_dir or os.path.join(OUTD, stamp)
    if write:
        os.makedirs(out_dir, exist_ok=True)
    ring = deque()                       # (start frame, block) covering the last PRE s
    caps, done, index = [], 0, []
    frame, ai = 0, 0
    diffs, live_r, ours = [], [], []
    quiet = io.StringIO()
    t0 = time.time()
    for n, r_live in zip(blocks["n"], blocks["rms"]):
        n = int(n)
        while ai < len(acts) and acts[ai]["f"] <= frame:
            with contextlib.redirect_stdout(quiet):
                sw = _apply(g, acts[ai])
            if sw is not None:
                at = frame + sw["lead"]
                cap = {"start": max(0, at - int(PRE * SR)), "end": at + int(POST * SR), "at": at, "meta": sw, "parts": []}
                for f0, b in ring:                     # what was already played inside the window
                    lo, hi = max(f0, cap["start"]), min(f0 + len(b), frame)
                    if hi > lo:
                        cap["parts"].append(b[lo - f0:hi - f0])
                caps.append(cap)
            ai += 1
        with g._lock:
            out = g._block(n)
        r = float(np.sqrt(np.mean(np.square(out)))) if n else 0.0
        diffs.append(abs(r - float(r_live)))
        live_r.append(float(r_live))
        ours.append(r)
        ring.append((frame, out))
        while ring and ring[0][0] + len(ring[0][1]) < frame - int(PRE * SR):
            ring.popleft()
        for cap in list(caps):
            lo, hi = max(frame, cap["start"]), min(frame + n, cap["end"])
            if hi > lo:
                cap["parts"].append(out[lo - frame:hi - frame])
            if frame + n >= cap["end"]:
                caps.remove(cap)
                done += 1
                if write and cap["parts"]:
                    m = cap["meta"]
                    c = m["cue"]
                    name = f"{done:03d}_{os.path.splitext(os.path.basename(c['track'] or 'x'))[0][:40]}"
                    p = os.path.join(out_dir, name + ".flac")
                    sf.write(p, np.concatenate(cap["parts"]), SR)
                    index.append({"file": os.path.basename(p), "switch_at_s": round((cap["at"] - cap["start"]) / SR, 3),
                                  "session_s": round(cap["at"] / SR, 2), "wall": m["wall"], "built": m["built"],
                                  "to": c["track"], "reason": c["reason"], "style": c["style"],
                                  "route": (c.get("route") or {}).get("style")})
        frame += n
    d = np.array(diffs)
    lr = np.array(live_r)
    tol = 1e-5 + 1e-3 * lr
    rep = {"session": stamp, "blocks": int(len(d)), "seconds": round(frame / SR, 1), "switches": done,
           "blocks_matching": round(float((d <= tol).mean()), 5) if len(d) else None,
           "worst_rms_diff": round(float(d.max()), 6) if len(d) else None,
           "first_mismatch_s": (round(float(np.argmax(d > tol)) * float(np.mean(blocks["n"])) / SR, 1)
                                if len(d) and (d > tol).any() else None),
           "rebuild_s": round(time.time() - t0, 1)}
    if write:
        json.dump({"report": rep, "switches": index}, open(os.path.join(out_dir, "index.json"), "w", encoding="utf-8"),
                  indent=1)
    return rep


def selftest(seconds: float = 75.0) -> dict:
    """A live-style player (threads, no sound card) driven like the app drives it, then rebuilt from its logs."""
    import random
    import threading
    from .players import LocalPlayer, ActionLog
    from .cue import Cue
    from .analysis import cache_key
    from .train_libs import training_library
    lib = training_library()
    ok = [t for t in lib.tracks if t.duration > 150 and len(getattr(t, "downbeats", []) or []) > 40
          and os.path.exists(os.path.join(HERE, "cache", "stems", cache_key(t.path) + "_rhythm.flac"))]
    rng = random.Random(3)
    A, B, C = rng.sample(ok, 3)
    for t in (A, B, C):
        _TRACKS[t.path] = t
    stings = glob.glob(os.path.join(HERE, "cache", "stems", "*_impact_*.wav"))[:1]
    test_dir = os.path.join(HERE, "cache", "live", "selftest")
    os.makedirs(test_dir, exist_ok=True)
    p = LocalPlayer(stream=False, log=False)
    lg = ActionLog()
    lg.path, lg.bpath = os.path.join(test_dir, "t.actions.jsonl"), os.path.join(test_dir, "t.blocks.bin")
    for f in (lg.path, lg.bpath):
        if os.path.exists(f):
            os.remove(f)
    p._act_log = lg
    p._act("init", volume=p._volume, sr=p.SR, cache_size=p._cache_size, stem_level=1, acc_level=1)
    stop = threading.Event()
    buf = np.zeros((2048, 2), np.float32)

    def card():                         # a sound card that pulls blocks at 2x real time
        while not stop.is_set():
            p._callback(buf, 2048, None, None)
            time.sleep(2048 / p.SR / 2)
    th = threading.Thread(target=card, daemon=True)
    th.start()
    clock = lambda: p._frames / p.SR
    wait = lambda s: time.sleep(s / 2)

    def at_bar(t, ahead):
        return float(t.next_bar((p.position() or 0) + ahead))
    p.play(Cue(A, 30.0, 0.5, 0.0, "test", style="punch"))
    wait(6)
    p.set_layer(0.4, 0.8); wait(3)
    p.set_melody(0.3, 0.5); wait(3)
    p.set_melody(1.0, 0.5); p.set_layer(1.0, 0.25)
    p.set_tone(0.6, 1.5); wait(3)
    p.set_tone(0.0, 1.0); p.set_scoop(0.5, 0.5)
    if stings:
        p.stinger(stings[0], 0.8, 1.0)
    wait(3)
    if stings:                                     # moment accents: a thinned stretch, a hit, everything back
        f = p._frames + p.SR // 2
        p.accent([(stings[0], f, 0.0, 0.8), (stings[0], f + p.SR, 0.3, 0.8)],
                 [(f, (1, 0, 0, 1, 0, 0, 0.8), 0.05), (f + p.SR, (0.6, 1, 0, 0, 0, 0, 1), 0.2), (f + 2 * p.SR, p.LANE_OPEN, 0.5)])
        wait(1.8)
        p.accent((), [(p._frames + 3000, p.LANE_OPEN, 0.3)], cut=True)
        wait(1)
    p.set_trim(0.5, 1.0); wait(2); p.set_trim(1.0, 0.5)
    p.volume = 0.7
    p.play(Cue(B, 60.0, 2.0, 0.0, "test:route", at=at_bar(A, 4.0), style="blend",
               route={"style": "xfade1", "dur": 4 * B._period(), "fallback": "blend"}))
    wait(14)
    a = float(B.next_bar((p.position() or 0) + 1.0))
    p.set_loop((a, a + 4 * B._period())); wait(8); p.set_loop(None); wait(2)
    p.play(Cue(C, 40.0, 1.0, 0.0, "test:punch", at=at_bar(B, 3.0), style="punch"))
    wait(10)
    p.rest_release = (1.0, 0.05)
    p.set_trim(0.2, 0.5); wait(3)
    p.play(Cue(A, 90.0, 1.5, 0.0, "test:seam", at=at_bar(C, 3.0), style="seam"))
    while clock() < seconds:
        time.sleep(0.05)
    stop.set()
    th.join()
    lg.flush()
    rep = rebuild("t", folder=test_dir, out_dir=os.path.join(test_dir, "out"))
    rep["songs"] = [A.title, B.title, C.title]
    return rep


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    if cmd == "list":
        print("\n".join(sessions()) or "no sessions yet")
    elif cmd == "rebuild":
        st = sys.argv[2] if len(sys.argv) > 2 else (sessions() or [None])[-1]
        print(json.dumps(rebuild(st), indent=1))
    elif cmd == "selftest":
        print(json.dumps(selftest(), indent=1))
