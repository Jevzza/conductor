"""Run the REAL Conductor app, live and in real time, against a recorded mission: the recorded
bridge events are written into a private events file at the pace they happened, exactly as the
game mod writes them, and the unmodified app (`python -m conductor run`) plays through the speakers.
Nothing is pre-rendered. The review page starts this and plays the gameplay video in sync.

    python -m conductor.live_replay [video_seconds]
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REC = os.path.join(HERE, "recordings", "darktide_2026-11-18_mission9.jsonl")
VIDEO_ZERO = 32.42                 # recording time at the gameplay video's 0:00
LIVE = os.path.join(HERE, "review", "live")
EVENTS = os.path.join(os.environ.get("TEMP", "/tmp"), "conductor_live_replay.jsonl")


def rewrite_event(ev: dict, raw: str, playlist=None, level=80):
    """One recorded line for the replay: None = drop it. Focus mutes and `user` lines (old thumbs, downvotes) are dropped
    (a replay must never change the downvote list); the volume line becomes a Conductor session at `level`, HUD off."""
    if ev.get("k") in ("focus", "user"):
        return None
    if ev.get("k") == "volume":
        ev.update(master=100, music=100, level=level, direction="conductor", enabled=True, hud=False)
        if playlist:
            ev["playlist"] = playlist
        return json.dumps(ev)
    return raw


def _status(**kw):
    os.makedirs(LIVE, exist_ok=True)
    tmp = os.path.join(LIVE, "status.json.tmp")
    json.dump(dict(kw, updated=time.time()), open(tmp, "w", encoding="utf-8"))
    os.replace(tmp, os.path.join(LIVE, "status.json"))


def write_playlists():
    """The watch page's playlist menu: [[name, songs ready]]."""
    from . import playlists as _pls
    rows = [[n, _pls.counts(f)[0]] for n, f in _pls.all_playlists().items()]
    json.dump(rows, open(os.path.join(HERE, "review", "live_sim", "playlists.json"), "w", encoding="utf-8"))


def main(video_from: float = 0.0, playlist: str = "Darktide II", rec: str | None = None, vt0: float | None = None,
         model: str | None = None, eval_path: str | None = None, until: float | None = None, live_dir: str | None = None,
         stream: bool = False):
    """eval_path (2026-12-12 goal checks): the real app, silent, its own lock / events / status dir, logging what it
    did to eval_path; stops when the recording reaches game time `until`."""
    global LIVE, EVENTS
    if live_dir:
        LIVE = live_dir
        EVENTS = os.path.join(live_dir, "events.jsonl")
    """2026-12-11 watch page: any recording (rec), its video's game-clock zero (vt0), any net (model). Every decision
    the net takes is traced to review/live/trace.jsonl for the page. playlist "" = the recording's own."""
    os.makedirs(LIVE, exist_ok=True)
    trace = os.path.join(LIVE, "trace.jsonl")
    open(trace, "w").close()
    open(EVENTS, "w").close()
    # the app saves the playlist it switches to as the user's choice; put the real one back after
    from . import app as _app, playlists as _pls
    saved = _app.load_config().get("playlist")
    if playlist and playlist in _pls.all_playlists():       # start on the picked playlist, not switch to it mid-song
        _pls.set_current(playlist)
    write_playlists()
    log = open(os.path.join(LIVE, "app.log"), "w", encoding="utf-8", buffering=1)
    _status(state="starting", video_from=video_from)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", CONDUCTOR_TRACE=trace,
               CONDUCTOR_PLAYER_VIEW=os.path.join(LIVE, "player.json"))
    env.setdefault("CONDUCTOR_ACCENTS", "1")               # moment accents: heard here before they go into a game
    if model:
        env.update(CONDUCTOR_MODEL=model, CONDUCTOR_DJ_STEMS="1", CONDUCTOR_EVENTS="1", CONDUCTOR_EV="1")
        side = os.path.splitext(model)[0] + ".env.json"        # the move list / rules this net was trained with
        if os.path.exists(side):
            env.update(json.load(open(side, encoding="utf-8")))
    pcm = os.path.join(LIVE, "audio.pcm")
    for f in (pcm, pcm + ".json"):
        try:
            os.remove(f)
        except OSError:
            pass
    if stream:                                     # 2026-12-12: the sound goes to the page's browser, not the speakers here
        env.update(CONDUCTOR_SILENT="1", CONDUCTOR_STREAM=pcm)
    if eval_path:
        open(eval_path, "w").close()
        env.update(CONDUCTOR_SILENT="1", CONDUCTOR_EVAL=eval_path, CONDUCTOR_LOCK_PORT="47614",
                   TEMP=live_dir or env.get("TEMP", ""))          # its own status / log files, not the game's
    app = subprocess.Popen([sys.executable, "-m", "conductor", "run", "--events", EVENTS, "--player", os.environ.get("CONDUCTOR_LIVE_PLAYER", "local")],
                           cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                           encoding="utf-8", errors="replace")
    ready = threading.Event()

    def pump():
        for line in app.stdout:
            log.write(f"{time.time():.2f} {line}")
            if line.startswith("Conductor:") or "already running" in line:
                ready.set()
    threading.Thread(target=pump, daemon=True).start()
    if not ready.wait(60) or app.poll() is not None:
        _status(state="failed", reason="the app did not start (is the real Conductor app already running?)")
        app.kill()
        return
    # 2026-12-22 user: never full volume. The page's slider, else the level the game last played at (goal checks: always 80)
    try:
        level = max(0.0, min(1.0, float(open(os.path.join(LIVE, "volume.txt")).read().strip()))) * 100
    except (OSError, ValueError):
        level = _app.saved_volume("game") * 100
    level = 80 if eval_path else round(level)
    lines = []
    for raw in open(rec or REC, encoding="utf-8"):
        try:
            ev = json.loads(raw)
        except ValueError:
            continue
        t = ev.get("t")
        # the mission was recorded with the in-game music slider at 0 and the native direction, and
        # with alt-tab focus mutes: replay it as a Conductor session instead
        raw = rewrite_event(ev, raw, playlist, level)
        if raw is None:
            continue
        lines.append((t, raw if raw.endswith("\n") else raw + "\n"))
    t_from = (VIDEO_ZERO if vt0 is None else vt0) + video_from
    out = open(EVENTS, "a", encoding="utf-8", buffering=1)
    k = 0
    while k < len(lines) and (lines[k][0] is None or lines[k][0] <= t_from):   # everything up to here at once
        out.write(lines[k][1]); k += 1
    start = time.time()
    vol_p = os.path.join(LIVE, "volume.txt")         # the review page's music slider (0..1)
    vol_m = None

    def volume():
        nonlocal vol_m
        try:
            m = os.path.getmtime(vol_p)
        except OSError:
            return
        if m == vol_m:
            return
        vol_m = m
        try:
            v = max(0.0, min(1.0, float(open(vol_p).read().strip())))
        except ValueError:
            return
        # the same event the mod sends when you move its sliders
        out.write(json.dumps({"k": "volume", "t": t_from + time.time() - start, "master": 100, "music": 100,
                              "level": round(v * 100), "enabled": True}) + chr(10))
    volume()
    _status(state="running", video_from=video_from, start_wall=start, pid=app.pid, playlist=playlist, t_from=t_from,
            model=os.path.basename(model) if model else "live")
    try:
        while k < len(lines) and app.poll() is None:
            volume()
            t, raw = lines[k]
            if until is not None and t is not None and t > until:
                break
            if t is not None:
                wait = start + (t - t_from) - time.time()
                if wait > 0:
                    time.sleep(min(wait, 0.2))
                    continue
            out.write(raw); k += 1
        while app.poll() is None and until is None:
            volume()
            time.sleep(0.2)
    finally:
        app.kill()
        if saved:
            try:
                _pls.set_current(saved)
            except Exception:
                pass
        _status(state="stopped", video_from=video_from)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--json":                     # the watch page: {"from", "rec", "vt0", "model", "playlist"}
        j = json.loads(a[1])
        main(float(j.get("from", 0)), j.get("playlist", ""), j.get("rec"), j.get("vt0"), j.get("model"),
             j.get("eval"), j.get("until"), j.get("live_dir"), bool(j.get("stream")))
    else:
        main(float(a[0]) if a else 0.0, a[1] if len(a) > 1 else "Darktide II")
