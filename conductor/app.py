"""The long-running Conductor app: started by the game mod (or by hand), plays until the game exits.

Lifecycle
  * single instance (a localhost socket acts as the lock): a second launch exits immediately
  * settings come from config.json next to the package, so the mod needs no arguments
  * writes %TEMP%\\conductor_status.txt every couple of seconds:
        line 1 now-playing title, line 2 its rating, line 3 unix time (heartbeat)
    the bridge uses the heartbeat to know the app is alive (and only then mutes game music); line 2 "idle" = the app is
    alive but Conductor is out (no supported graphics card, or the net is restarting): the game's own music plays
  * the Conductor net (net_director.NetDirector) is the only thing that picks music
  * exits when the game process is gone, so nothing is left running
  * bridge `volume` events set the playback level: master × music × level, all 0..100
"""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import time

from .events import DEFAULT_EVENT_PATH, FileTail
from .library import Library
from .profile import GameState, Profile
from .downvotes import DEFAULT_PATH, Downvotes, MIN_LEFT, migrate

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(HERE, "config.json")
STATUS_PATH = os.path.join(os.environ.get("TEMP", "/tmp"), "conductor_status.txt")
_EVAL = os.environ.get("CONDUCTOR_EVAL")                 # 2026-12-12: goal-check log of the real app in real time
_eval_t = [0.0]
_EVAL_GT: dict = {}


def _eval_row(state, player, intent, game_t) -> None:
    if game_t is None:
        return
    g = state.params.get
    boss = int(intent == "boss" or state.states.get("music_combat") == "boss")
    if _EVAL_GT.get("gt") != game_t:                  # game clock between events: + time since the last one
        _EVAL_GT.update(gt=game_t, mono=time.monotonic())
    rec = {"k": "row", "t": round(float(game_t) + time.monotonic() - _EVAL_GT["mono"], 2),
           "foe": float(g("foe_20", 0) or 0), "kills": float(g("kills_5s", 0) or 0),
           "top": float(getattr(player, "_mel_target", 1.0) or 0), "lay": float(getattr(player, "_layer_target", 1.0) or 0),
           "dr": float(getattr(player, "_drums_target", 1.0) or 0), "boss": boss}
    with open(_EVAL, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


def _eval_moment(name, move, delay, game_t) -> None:
    """A game moment and how the music answered it (reflex.py); move None = left alone."""
    if game_t is None or not _EVAL:
        return
    t_ = float(game_t) + (time.monotonic() - _EVAL_GT["mono"] if _EVAL_GT.get("gt") == game_t else 0.0)
    with open(_EVAL, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"k": "moment", "t": round(t_, 2), "name": name, "move": move,
                             "delay": None if delay is None else round(delay, 2)}) + "\n")


def _eval_cue(cue, director, cur, game_t) -> None:
    if game_t is None:
        return
    try:
        from .net_director import _phase_ms
        ph = _phase_ms(cur, cue)
    except Exception:
        ph = None
    song = getattr(director, "_song", (None, time.monotonic()))
    t_ = float(game_t) + (time.monotonic() - _EVAL_GT["mono"] if _EVAL_GT.get("gt") == game_t else 0.0)
    rec = {"k": "cue", "t": round(t_, 2), "net": bool(getattr(director, "net_active", False)),
           "cue": cue.describe()[:160], "reason": cue.reason, "style": cue.style, "fade": cue.fade,
           "join": (cue.route or {}).get("style"), "layered": bool((cue.route or {}).get("layered")),
           "same_song": cur is not None and cue.track is not None and cue.track.path == cur.path,
           "action": cue.action, "beat_phase_ms": ph, "at": cue.at, "start": cue.start,
           "song_s": round(time.monotonic() - song[1], 1) if song and song[1] else None,
           "song_len": round(float(cur.duration), 1) if cur is not None else None}
    with open(_EVAL, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")


_VIEW = os.environ.get("CONDUCTOR_PLAYER_VIEW")       # 2026-12-11 watch page: what the player is doing, 4x a second
_view_cues: list = []
_view_moments: list = []
_view_t = [0.0]


def _cue_view(cue, prev_track, prev_pos) -> dict:
    r = cue.route or {}
    return {"wall": round(time.time(), 2), "path": getattr(cue.track, "path", None), "title": getattr(cue.track, "title", None),
            "from": getattr(prev_track, "path", None), "from_pos": None if prev_pos is None else round(float(prev_pos), 2),
            "at": cue.at, "start": round(float(cue.start), 2), "fade": cue.fade, "delay": cue.delay, "style": cue.style,
            "action": cue.action, "reason": cue.reason, "join": r.get("style") or r.get("name"),
            "dur": r.get("dur"), "layered": bool(r.get("layered")),
            "layers": [{k: l.get(k) for k in ("name", "t0", "t1", "stems") if k in l} for l in (r.get("layers") or [])
                       if isinstance(l, dict)][:8],
            "loop": list(cue.loop) if cue.loop else None, "layer": cue.layer}


def _view_write(player, cues) -> None:
    try:
        snap = player.snapshot()
        snap.update(wall=round(time.time(), 3), cues=cues[-40:], moments=_view_moments[-400:])
        tmp = _VIEW + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(snap, fh, default=str)
        os.replace(tmp, _VIEW)
    except Exception:
        pass
LOCK_PORT = int(os.environ.get("CONDUCTOR_LOCK_PORT", "47613"))   # eval runs use their own

# Vanilla-style mixing. dB below normal while something important is being said.
DUCK_DIALOGUE_DB = -9.0     # 2026-12-01 user: -4 dB under the mission giver was too little to hear
DUCK_VOICE_DB = -8.0
# 2026-12-01 user: duck under story speech too (announcer, conversations, NPCs), not combat barks.
# The mod sends one "vo" event when a line starts, with no length: duck for STORY_HOLD_S after the last one.
STORY_CATS = ("vox_", "conversations_", "npc_", "mission_giver")
STORY_HOLD_S = 4.5
DUCK_CINEMATIC_DB = -16.0   # (unused since 2026-12-08: cutscenes now fade Conductor fully out)
# 2026-12-08 user: "autodetect cutscenes and pause the conductor and let the game's music play". The mod un-mutes the
# game's music in these states (and while its cinematic manager plays a story); the app fades fully out meanwhile.
# "mission_briefing" is the Valkyrie LOADING screen, not a cutscene: the music plays on there (user 2026-12-12).
# 2026-12-18 user: the mission intro walk-in (mission_intro) is not a cutscene: the music plays over it.
CUTSCENE_STATES = ("cinematic", "cinematic_pot", "victory", "defeat")
CUTSCENE_FADE_S = 1.0
# 2026-12-15 user: "zero hard-coded anything" - the hub level, presence, scoop / danger ducks, micro-lulls and silent
# rests that lived here are gone. Only speech ducking and cutscene / alt-tab / closed-game fades remain.
DUCK_ATTACK_S = 0.12
DUCK_RELEASE_S = 0.6
FOCUS_FADE_S = 0.25
DUCK_HOLD_S = 1.5        # the mission-giver flag drops out between words; stay ducked through gaps

DEFAULT_CONFIG = {
    "music": "",              # none until a playlist is added
    "profile": os.path.join(HERE, "profiles", "darktide.json"),
    "game_process": "Darktide.exe",
    "player": "local",
    "net_director": "auto",   # auto: on when the net is installed and the graphics card can run it; false: Conductor off
}


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, encoding="utf-8") as f:
            cfg.update(json.load(f))
    else:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
    return cfg


class _Log:
    """pythonw has no console: mirror output to cache/conductor.log."""

    def __init__(self, path: str):
        self.f = open(path, "a", encoding="utf-8", buffering=1)
        self.f.write(f"\n===== Conductor started {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")

    def write(self, s):
        self.f.write(s)

    def flush(self):
        self.f.flush()


RECORDINGS = os.path.join(HERE, "recordings")
KEEP_RECORDINGS = None    # 2026-12-08: recordings are training data for the Conductor net - keep them all


def archive_sessions(game: str = "darktide") -> None:
    """Move bridge session archives (%TEMP%/conductor_events_<unix>.jsonl) into recordings/,
    named by date, and keep only the newest KEEP_RECORDINGS."""
    import glob
    import shutil
    os.makedirs(RECORDINGS, exist_ok=True)
    tmp = os.environ.get("TEMP", "/tmp")
    for src in glob.glob(os.path.join(tmp, "conductor_events_*.jsonl")):
        try:
            stamp = int(os.path.basename(src)[len("conductor_events_"):-len(".jsonl")])
        except ValueError:
            stamp = int(os.path.getmtime(src))
        dst = os.path.join(RECORDINGS, f"{game}_{time.strftime('%Y-%m-%d_%H%M%S', time.localtime(stamp))}.jsonl")
        try:
            shutil.move(src, dst)
        except OSError:
            pass
    auto = sorted(glob.glob(os.path.join(RECORDINGS, f"{game}_20*_*.jsonl")))
    for old in (auto[:-KEEP_RECORDINGS] if KEEP_RECORDINGS else []):
        try:
            os.remove(old)
        except OSError:
            pass


def file_last_session(path: str = DEFAULT_EVENT_PATH) -> None:
    """The game has closed: file its session now, not when the mod next starts (2026-12-13 user)."""
    try:
        if os.path.getsize(path) > 0:
            os.replace(path, os.path.join(os.path.dirname(path), f"conductor_events_{int(os.path.getmtime(path))}.jsonl"))
    except OSError:
        return                       # still held or not there: the mod files it at the next start, as before
    archive_sessions()


def _single_instance():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", LOCK_PORT))
        s.listen(1)
    except OSError:
        return None
    return s     # keep the socket alive for the process lifetime


def _game_running(image: str) -> bool:
    if not image:
        return True
    if os.name != "nt":            # Linux (Proton): the game is a Wine process whose command line names the exe
        try:
            # only the Wine process itself: its command line STARTS with a Windows path (S:\...\Darktide.exe).
            # Steam's wrappers also mention .../binaries/Darktide.exe once launch.sh skips the launcher; matching
            # them kept the app alive after the game closed, so Steam kept "running" a black screen (2026-11-24)
            # (procps pgrep: a literal backslash only matches as the bracket class [\], not \\)
            pat = r"^[A-Za-z]:[\].*[\]" + re.sub(r"([.+()$^|?*{}])", r"[\1]", image)
            out = subprocess.run(["pgrep", "-f", "-i", pat], capture_output=True, text=True, timeout=10)
            return out.returncode == 0
        except Exception:
            return True
    try:
        out = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {image}", "/NH"], capture_output=True,
                             text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=10)
        return image.lower() in out.stdout.lower()
    except Exception:
        return True   # if we can't tell, keep running


START_FADE_S = 3.0      # the first song of a session fades in over this
QUIET_START = 0.25      # the level before the game (or the listener) has said one, and none is remembered


def saved_volume(who: str) -> float:
    """2026-12-22 user: never full volume at start-up. The level `who` ("game" / "standalone") played at last time."""
    try:
        with open(os.path.join(HERE, "cache", "volume.json"), encoding="utf-8") as f:
            return max(0.0, min(1.0, float(json.load(f)[who])))
    except (OSError, ValueError, KeyError, TypeError):
        return QUIET_START


def save_volume(who: str, level: float) -> None:
    path = os.path.join(HERE, "cache", "volume.json")
    try:
        try:
            with open(path, encoding="utf-8") as f:
                d = dict(json.load(f))
        except (OSError, ValueError, TypeError):
            d = {}
        d[who] = round(float(level), 4)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(d, f)
        os.replace(path + ".tmp", path)
    except OSError as e:
        print("volume not remembered:", e, flush=True)


def _taper(slider: float) -> float:
    """Game volume sliders are perceptual, not linear. A square-law taper maps 50 % to about
    -12 dB (a cubic one, tried first, made 50 % far too quiet: -18 dB)."""
    v = max(0.0, min(1.0, slider / 100))
    return v ** 2


_feedback = {"id": 0, "text": ""}     # last confirmed user action, shown in game chat by the bridge
_status_extra = {"victory_through": False}   # status line 5 (CONDUCTOR_MISSION_END nets only)


def _write_status(track, downvotes: Downvotes, idle: bool = False) -> None:
    """line 1 title, 2 'dv <stamp>' (the downvote list's stamp: the mod re-reads conductor_downvotes.txt when it changes)
    or 'idle' (Conductor is out: the mod lets the game's own music play), 3 heartbeat (unix), 4 '<id>|<feedback text>'
    for the game chat, 5 'victory_through=1' while the net in charge plays the mission end (the bridge keeps the game's
    music off in victory)."""
    try:
        tmp = STATUS_PATH + ".tmp"
        title = track.title if track and not idle else ""
        dv = "idle" if idle else f"dv {downvotes.stamp()}" if downvotes is not None else "dv 0"
        vt = "victory_through=1" if _status_extra.get("victory_through") else ""
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(f"{title}\n{dv}\n{int(time.time())}\n{_feedback['id']}|{_feedback['text']}\n{vt}\n")
        os.replace(tmp, STATUS_PATH)
    except OSError:
        pass


def _say(text: str) -> None:
    _feedback["id"] += 1
    _feedback["text"] = text


def _leave_song(director) -> None:
    """Leave the playing song at once, as a blend: the net must pick another song (net_director.leave)."""
    fn = getattr(director, "leave", None)
    if fn is not None:
        fn()


def _playlist_for(track, playlist, director) -> str | None:
    """The playlist a downvote belongs to: the playing one, unless the track is not in the library and its folder
    belongs to another registered playlist."""
    if track is None or playlist is None:
        return playlist
    lib = getattr(director, "lib", None)
    if lib is not None and any(t.path == track.path for t in lib.tracks):
        return playlist
    try:
        from . import playlists as pls
        here = os.path.normcase(os.path.abspath(os.path.dirname(track.path)))
        for name, folder in pls.all_playlists().items():
            f = os.path.normcase(os.path.abspath(folder))
            if here == f or here.startswith(f + os.sep):
                return name
    except Exception:
        pass
    return playlist


_SNAP_N = ("_last_move", "_busy_until", "_blend")


def _snap(director) -> dict:
    """What a net decision may change when it commits a move: taken before the tick."""
    return {k: director.__dict__.get(k) for k in _SNAP_N}


def _restore(director, snap) -> None:
    """A cue was dropped: the net's last move and its busy time go back to what they were before the tick."""
    for k, v in snap.items():
        object.__setattr__(director, k, v)


def _handle_user(ev, player, director, downvotes, playlist=None) -> None:
    action = ev.data.get("action")
    if action == "add_playlist":                                 # mod options text field (2026-11-22)
        from . import addlist
        url = str(ev.data.get("url") or "").strip()
        if "spotify.com" not in url and not url.startswith("spotify:") and not addlist.is_youtube(url):
            msg = "That isn't a Spotify or YouTube Music playlist link"
        else:
            msg = "Adding the playlist - progress shows on screen" if addlist.start(url) else "Already adding a playlist - add the next one when it's done"
        print("★ " + msg, url, flush=True)
        _say(msg)
        return
    if downvotes is None:
        return
    if action == "undownvote":
        e = downvotes.remove(str(ev.data.get("id") or ""))
        downvotes.write_mirror()
        if e is None:
            _say("That song isn't on the downvoted list any more.")
        else:
            print(f"★ back in {e['playlist']}: {e['title']}", flush=True)
            _say(f'"{e["title"]}" is back in {e["playlist"]}.')
        return
    if action != "downvote":
        return
    track = player.now_playing() or director.track
    if track is None:
        _say("Nothing is playing, so there is nothing to downvote.")
        return
    pl = _playlist_for(track, playlist if playlist is not None else downvotes.playlist, director)
    if pl is None:
        _say("Nothing is playing, so there is nothing to downvote.")
        return
    if downvotes.has(track, pl):
        _say(f'"{track.title}" is already downvoted.')
        _leave_song(director)
        return
    lib = getattr(director, "lib", None)
    if lib is not None and downvotes.left_after(pl, track, lib.tracks) < MIN_LEFT:
        _say(f'Can\'t downvote "{track.title}": {pl} would have fewer than {MIN_LEFT} songs left.')
        return
    downvotes.add(pl, track)
    downvotes.write_mirror()
    print(f"★ downvoted ({pl}): {track.title}", flush=True)
    _say(f'"{track.title}" has been downvoted and will no longer be played.')
    _leave_song(director)


_dropped: dict = {}      # downvoted songs a director tried to start (log once)
STALE_S = 20.0         # seconds without any event from the game mod = the game is gone (or hung): fade out
STINGER_EVENTS = {"knocked_down": ("downed", 0.92), "dead": ("died", 0.88)}   # event, music level under it (≈ no duck)
_last_player_state = {"v": None}



def _no_console_windows() -> None:
    """Any child process (ffmpeg for tempo matching, decoders...) must never open a console window:
    from the windowless background app each one flashed a CMD window and tabbed you out of the game."""
    if os.name != "nt" or getattr(subprocess.Popen, "_no_window", False):
        return
    base = subprocess.Popen

    class Popen(base):
        _no_window = True

        def __init__(self, *a, **k):
            k["creationflags"] = k.get("creationflags", 0) | subprocess.CREATE_NO_WINDOW
            super().__init__(*a, **k)
    subprocess.Popen = Popen


def net_switches() -> dict:
    """The rules the installed net was trained with (<model>.env.json next to it) -> environment, before anything of the
    net is imported. Without the file nothing changes; what is already set wins."""
    p = os.environ.get("CONDUCTOR_MODEL") or os.path.join(HERE, "models", "conductor_net.pt")
    try:
        with open(os.path.splitext(p)[0] + ".env.json", encoding="utf-8") as fh:
            sw = {str(k): str(v) for k, v in json.load(fh).items() if str(k).startswith("CONDUCTOR_")}
    except (OSError, ValueError, AttributeError):
        return {}
    for k, v in sw.items():
        os.environ.setdefault(k, v)
    return sw


NET_MIN_MB = 7500      # the net holds ~2 GB of the card's memory during a mission, next to the game: 8 GB cards and up
NET_MIN_CC = 7.5       # CUDA builds: the oldest chip the shipped PyTorch (cu128) runs on (GTX 16 / RTX 20). Not used on ROCm.
NEEDS = "a graphics card with 8 GB or more (NVIDIA, or AMD on a supported setup)"
# asked of PyTorch in a child process: no GPU memory is held by the app for asking. torch.cuda is also the ROCm (AMD) API;
# torch.version.hip tells the two apart.
_GPU_PROBE = """import json, torch
gpus = []
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        gpus.append({"name": p.name, "mb": p.total_memory / 2**20, "cc": float(f"{p.major}.{p.minor}")})
print(json.dumps({"hip": bool(getattr(torch.version, "hip", None)), "gpus": gpus}))
"""


def _gpu_probe() -> dict | None:
    """{"hip": ROCm build?, "gpus": [{name, mb, cc}]} as PyTorch sees them; None when PyTorch couldn't be asked (failed or
    timed out: tried twice)."""
    for _ in range(2):
        try:
            out = subprocess.run([sys.executable, "-c", _GPU_PROBE], capture_output=True, text=True, timeout=60,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if out.returncode == 0 and out.stdout.strip():
                return json.loads(out.stdout.strip().splitlines()[-1])
        except Exception:
            pass
    return None


def _smi_mb() -> list[float] | None:
    """Total memory of each graphics card from the driver's own tool (nvidia-smi, else rocm-smi), when PyTorch couldn't
    be asked; None when neither tool answers."""
    import shutil
    for cmd in (["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                ["rocm-smi", "--showmeminfo", "vram", "--json"]):
        if shutil.which(cmd[0]) is None:
            continue
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=20,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception:
            continue
        if out.returncode != 0:
            continue
        if cmd[0] == "nvidia-smi":
            mb = [float(x) for x in out.stdout.split() if x.replace(".", "", 1).isdigit()]
        else:
            try:
                mb = [float(v.get("VRAM Total Memory (B)", 0)) / 2**20 for v in json.loads(out.stdout).values()
                      if isinstance(v, dict)]
            except ValueError:
                mb = []
        if mb:
            return mb
    return None


_HIDE = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")


def net_fits() -> str | None:
    """Why the Conductor net can't run here, or None when it can. Only "no graphics card found" (and a card that is too
    small / too old) keeps Conductor off for the card; PyTorch failing to answer is said as such."""
    if not os.path.exists(os.environ.get("CONDUCTOR_MODEL") or os.path.join(HERE, "models", "conductor_net.pt")):
        return "no Conductor net installed"
    hidden = [k for k in _HIDE if os.environ.get(k) in ("", "-1")]
    if hidden:
        return f"graphics cards hidden ({' / '.join(hidden)})"
    info = _gpu_probe()
    if info is None:                                     # PyTorch couldn't be asked: what does the driver say?
        mb = _smi_mb()
        if not mb:
            return "no graphics card found"
        if max(mb) < NET_MIN_MB:
            return "the graphics card is too small"
        return "PyTorch could not be started to use the graphics card (it failed or timed out twice)"
    if not info.get("gpus"):
        return "no graphics card found"
    if not any(g.get("mb", 0) >= NET_MIN_MB and (info.get("hip") or g.get("cc", 0) >= NET_MIN_CC) for g in info["gpus"]):
        return "the graphics card is too small or too old"
    return None


def net_on(cfg: dict) -> str | None:
    """None when the Conductor net can play here, else why Conductor stays off. CONDUCTOR_NET=1 / 0 wins (tests, dev);
    config "net_director": false switches Conductor off, true skips the graphics card check."""
    if os.environ.get("CONDUCTOR_NET") in ("0", "1"):
        return None if os.environ["CONDUCTOR_NET"] == "1" else "switched off (CONDUCTOR_NET=0)"
    want = cfg.get("net_director", "auto")
    if want is False:
        return 'switched off in config.json ("net_director": false)'
    return None if want is True else net_fits()


# 2026-12-20 (AMD / no card): these reasons are about the graphics card only - the net then tries the processor
# (net_director.preflight: only if one decision there fits its budget). Anything else keeps Conductor off.
_CARD_WHY = ("no graphics card found", "the graphics card is too small", "graphics cards hidden")


def on_cpu_instead(why: str | None) -> bool:
    """Is `why` (net_on) a graphics card reason, so the net may play on the processor instead?"""
    return bool(why) and why.startswith(_CARD_WHY)


def cpu_start(director, why: str) -> str | None:
    """No usable card (why): the net on the processor, one dry decision timed. None: it plays; else why Conductor stays
    off - too slow, or anything failing (logged with its traceback; never a crash)."""
    try:
        director.start_on_cpu(why)
        return director.preflight()
    except Exception as e:
        import traceback as _tb
        print("Conductor net could not start on the processor:\n" + _tb.format_exc(), flush=True)
        return f"the net could not start on the processor ({type(e).__name__}: {str(e).splitlines()[0][:100] if str(e) else '-'})"


def off_message(why: str) -> str:
    """The one line the app log and the game chat show when Conductor stays off."""
    if why.startswith("switched off"):
        return f"Conductor is off: {why}. The game's own music plays."
    if why.startswith("no Conductor net"):
        return "Conductor is off: no Conductor net is installed. The game's own music plays."
    if why.startswith("PyTorch could not"):
        return f"Conductor is off: {why}. Restart the game to try again. The game's own music plays."
    return f"Conductor is off on this PC ({why}): it needs {NEEDS}. The game's own music plays."


def _off(args, cfg, why: str) -> None:
    """Conductor stays off (user 2026-12-20: PCs that can't run the net are not supported). The heartbeat goes on with
    "idle" as line 2, so the mod sees the app, lets the game's own music play and shows the one line in the chat once;
    nothing is played. Exits with the game."""
    msg = off_message(why)
    print("♪ " + msg, flush=True)
    _say(msg)
    t0 = last_check = time.monotonic()
    again = True                    # said once more after 10 s: the mod watches the chat line once it has seen "idle"
    try:
        while True:
            if again and time.monotonic() - t0 >= 10.0:
                again = False
                _say(msg)
            _write_status(None, None, idle=True)
            if args.background and time.monotonic() - last_check >= 3.0:
                last_check = time.monotonic()
                if not _game_running(cfg.get("game_process", "")):
                    print("Game closed; exiting.")
                    file_last_session()
                    return
            time.sleep(2.0)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            os.remove(STATUS_PATH)
        except OSError:
            pass


def net_lacks(folder: str) -> bool:
    """Was this playlist processed before the net was there, or for an older one? (most of its songs without the net's own
    data, or without the loudness per second it reads since 2026-12-21)"""
    from .library import scan
    from .nn import gpu_render as G, gpu_routes as GR, heard as HD
    S = GR.struct() if os.path.exists(GR.STRUCT) else {}
    keys = lambda p: G.key_for(p) or G.key_for(os.path.splitext(os.path.basename(p))[0])
    songs = scan(folder)
    known = sum(1 for k in map(keys, songs) if k and k in S and HD._energy(k, S[k]) is not None)
    return known < len(songs) / 2


def _game_music(mix: dict) -> bool:
    """Conductor fades out and the game's own music plays: a cutscene, or the net restarting after a failure."""
    return bool(mix.get("cinematic") or mix.get("net_down"))


def _net_watch(director, mix: dict) -> tuple[bool, bool]:
    """(the net is out, that changed now). Out = the net failed and is restarting: Conductor fades out (_game_music),
    the status line says "idle" so the mod lets the game's music play, and the chat says why once."""
    down = bool(getattr(director, "down", False))
    if down == bool(mix.get("net_down")):
        return down, False
    mix["net_down"] = down
    print("♪ Conductor out: the net is restarting - the game's music plays" if down
          else "♪ Conductor back: the net is running again", flush=True)
    if down and getattr(director, "off", None) is None:    # (off for good: its own line, from director.notes)
        _say("The music net stopped - the game's own music plays while it restarts.")
    return down, True


def run(args) -> None:
    net_switches()
    from .nn import gpu as _gpu
    _gpu.live()                                          # 2026-12-20: the live app may play the net on the processor
    import conductor as _pkg
    from . import smooth
    if os.environ.get("CONDUCTOR_SMOOTH", "0") == "1":   # 2026-12-21: gaps in the live music (smooth.py); off until measured again
        smooth.start()
    _pkg.LIVE_APP = True                                 # keeps normal priority when the net loads (moments.py)
    # 2026-11-29: single-row model predictions on every core stalled each other under load (1.3 s each
    # while the game ran); one thread is 3x faster even lightly loaded
    try:
        import os as _os
        _os.environ["OMP_NUM_THREADS"] = "1"
        import sklearn.ensemble  # noqa: F401  (load OpenMP now so the limit applies)
        from threadpoolctl import threadpool_limits as _tpl
        _tpl(1)
    except Exception:
        pass
    _no_console_windows()
    cfg = load_config()
    from . import playlists as pls
    lists = pls.all_playlists(cfg)
    current = cfg.get("playlist") if cfg.get("playlist") in lists else next(iter(lists), None)
    music = args.music or (lists.get(current) if current else cfg["music"])
    profile_path = args.profile or cfg["profile"]
    player_kind = args.player or cfg["player"]
    if args.background:
        os.makedirs(args.cache, exist_ok=True)
        sys.stdout = sys.stderr = _Log(os.path.join(args.cache, "conductor.log"))
    # 2026-12-02: launched by the game, the app is in Darktide's process tree, so OBS's game-only audio
    # capture (process tree) recorded the music too. Relaunch through a cmd that exits = no longer a child.
    if args.background and cfg.get("obs_record") and not cfg.get("obs_with_music") and not os.environ.get("CONDUCTOR_DETACHED"):
        try:
            import psutil
            par = psutil.Process().parent()
            if par and par.name().lower() == (cfg.get("game_process") or "Darktide.exe").lower():
                subprocess.Popen(["cmd", "/c", "start", "", sys.executable, "-m", "conductor"] + sys.argv[1:],
                                 env=dict(os.environ, CONDUCTOR_DETACHED="1"), creationflags=0x08000000)
                print("Relaunching outside the game's process tree (OBS records game audio only).")
                return
        except Exception as e:
            print("detach failed:", e)
    lock = _single_instance()
    if lock is None:
        print("Conductor is already running; exiting.")
        return
    archive_sessions()
    try:
        pls.write_index()           # the mod's playlist dropdown reads this
    except Exception as e:
        print("playlists.txt:", e)
    why_off = net_on(cfg)           # 2026-12-20: the net is the only player; where it can't run, Conductor stays off
    cpu_why = None
    if on_cpu_instead(why_off):     # no usable graphics card: the net on the processor, if that is fast enough (below)
        cpu_why, why_off = why_off, None
    if why_off:
        _off(args, cfg, why_off)
        lock.close()
        return

    # Fast start: only songs already processed by `conductor ingest`; never analyse while playing.
    lib = Library.build(music, args.cache, progress=lambda m: None, backfill=False, cached_only=True)
    if not lib.tracks:
        print(f"No playable audio found in {music}")
        return
    links = os.path.join(args.cache, "spotify_map.json")
    if os.path.exists(links):
        m = json.load(open(links, encoding="utf-8"))
        for t in lib.tracks:
            t.spotify_uri = m.get(t.path)
    profile = Profile.load(profile_path)
    state = GameState(profile)
    downvotes = Downvotes(DEFAULT_PATH)
    try:
        carried = migrate(downvotes, args.cache, lists)
        if carried:
            print(f"downvotes: {carried} old bans carried over", flush=True)
    except Exception as e:
        print("downvote migration skipped:", e, flush=True)
    downvotes.use(current)
    downvotes.write_mirror()
    # 2026-12-20 user: the Conductor net is the ONLY thing that picks music - missions and the hub. Before its first
    # decision a calm part of a random song plays; a failed net is restarted while the game's own music plays.
    from .net_director import NetDirector
    director = NetDirector(lib, downvotes=downvotes)
    if cpu_why:
        slow = cpu_start(director, cpu_why)
        if slow:
            _off(args, cfg, slow)
            lock.close()
            return
    net_dir = True
    print("♪ Conductor net: on (missions and the hub)", flush=True)

    def _warm():                    # 2026-11-28: the first change ran 6 s late loading the join styles
        try:
            from . import policy as _pol
            _pol.current()
        except Exception as e:
            print('warm-up skipped:', e, flush=True)
    import threading as _th
    _th.Thread(target=_warm, daemon=True).start()

    if player_kind == "local":
        from .players import LocalPlayer
        player = LocalPlayer(volume=args.volume if args.volume is not None else saved_volume("game"))
    elif player_kind == "spotify":
        from .players import SpotifyPlayer
        player = SpotifyPlayer(client_id=args.client_id or os.environ["SPOTIFY_CLIENT_ID"],
                               cache_path=os.path.join(args.cache, ".spotify_token"))
    else:
        from .players import NullPlayer
        player = NullPlayer()
    director.gs, director.player = state, player         # the net reads the game and rides the player's stems

    tail = FileTail(args.events)
    print(f"Conductor: {len(lib.tracks)} tracks from {music}, profile '{profile.game}'")
    print(f"  {downvotes.total()} downvoted songs; listening on {args.events}")

    mix = {"focus_muted": False, "dialogue": False, "voice": False, "story_until": 0.0, "cinematic": False,
           "presence": 1.0, "flags": None, "sent": None, "hud": False, "starting": hasattr(player, "set_trim"), "fade_until": 0.0}
    if mix["starting"]:
        player.set_trim(0.0, 0.01)                # silent until the first song, which then fades in
    playing_list = {"name": current}
    direction = {"name": "conductor"}

    def set_direction(name: str) -> None:
        nonlocal state, profile
        if name == direction["name"]:
            return
        new = Profile.load(profile_path, name)
        ns = GameState(new)
        ns.states, ns.params = state.states, state.params      # keep what the game already told us
        state, profile = ns, new
        director.gs = ns
        direction["name"] = new.direction
        _feedback["id"] += 1
        _feedback["text"] = ("Gameplay music: native game direction" if new.direction == "native"
                             else "Gameplay music: Conductor direction")
        print("direction →", new.direction)

    loading = {"name": None, "done": []}

    def switch_playlist(name: str) -> None:
        """Build the new library off the main loop (a first load can take minutes: tempo maps),
        so the music and the mod's heartbeat keep going; finish_switch swaps it in when ready."""
        lists_now = pls.all_playlists()
        if name in lists_now:
            _process_if_needed(name, lists_now[name])
        if name == playing_list["name"]:
            loading["name"] = None             # picked the current one again: cancel a pending switch
            return
        if name not in lists_now or name == loading["name"]:
            return
        loading["name"] = name
        import threading

        def work(path=lists_now[name]):
            try:
                lib_new = Library.build(path, args.cache, progress=lambda m: None, backfill=False,
                                        cached_only=True)
            except Exception as e:
                print("playlist load failed:", name, e)
                lib_new = Library([])
            loading["done"].append((name, lib_new))
        threading.Thread(target=work, daemon=True).start()

    processed_try = {}

    def _process_if_needed(name: str, folder: str) -> None:
        """user 2026-11-26: picking a folder that isn't processed yet processes it (progress bar on screen;
        the mod switches to it when it's done). Once per folder per session (unless songs were added)."""
        try:
            ready, total = pls.counts(folder)
        except Exception:
            return
        if total == 0 or processed_try.get(folder) == total or _EVAL or os.environ.get("CONDUCTOR_PLAYER_VIEW"):
            return
        fresh = total - ready
        if fresh <= 0:                         # an updated install: songs from before the net get its data now
            try:
                if not (net_dir and net_lacks(folder)):
                    return
            except Exception as e:
                print("net song data check:", e)
                return
        processed_try[folder] = total
        from . import addlist
        ok = addlist.start("local:" + folder)
        _feedback["id"] += 1
        what = f"{fresh} new songs" if fresh > 0 else "getting its songs ready for the neural net"
        _feedback["text"] = (f"Processing {name}: {what} - progress shows on screen" if ok
                             else "Already processing a playlist - pick it again when that's done")
        print("*", _feedback["text"], flush=True)

    def _safe_index() -> None:
        try:
            pls.write_index()
        except Exception as e:
            print("playlists.txt:", e)

    last_index = [time.monotonic()]
    grown = {"seen": None, "busy": False, "lib": None}

    def _load_new_songs() -> None:
        """2026-12-12: songs added to the playlist that is playing were only heard after a restart. When an add / process
        job has finished: the same playlist again with its new songs, built off the main loop."""
        from . import addlist
        try:
            st = os.path.getmtime(addlist.PROGRESS)
            with open(addlist.PROGRESS, encoding="utf-8") as f:
                state_ = (f.readline().rstrip("\n").split("|") + ["", "", ""])[2]
        except OSError:
            return
        if state_ == "running" or st == grown["seen"] or grown["busy"]:
            return
        grown["seen"], grown["busy"] = st, True
        name, had = playing_list["name"], len(director.lib.tracks)

        def work():
            try:
                folder = pls.all_playlists().get(name)
                if folder and pls.counts(folder)[0] > had:
                    new = Library.build(folder, args.cache, progress=lambda m: None, backfill=False, cached_only=True)
                    if len(new.tracks) > had:
                        grown["lib"] = (name, new)
            except Exception as e:
                print("new songs not loaded:", e, flush=True)
            finally:
                grown["busy"] = False
        import threading
        threading.Thread(target=work, daemon=True).start()

    def _take_new_songs() -> None:
        (name, new), grown["lib"] = grown["lib"], None
        if name != playing_list["name"] or loading["name"]:    # another playlist was picked meanwhile
            return
        cur = director.track                                   # the song playing plays on: same object, new neighbours
        if cur is not None:
            new.tracks = [cur if t.path == cur.path else t for t in new.tracks]
        n = len(new.tracks) - len(director.lib.tracks)
        director.lib = new
        _feedback["id"] += 1
        _feedback["text"] = f"{n} new song{'s' if n != 1 else ''} in {name} ({len(new.tracks)} in all)"
        print("*", _feedback["text"], flush=True)

    def finish_switch() -> None:
        name, new = loading["done"].pop(0)
        if name != loading["name"]:            # another choice came in meanwhile; that one wins
            return
        loading["name"] = None
        _feedback["id"] += 1
        if not new.tracks:
            _feedback["text"] = f"Playlist {name} isn't ready yet - its songs still need processing."
            print("playlist not ready:", name)
            return
        playing_list["name"] = name
        downvotes.use(name)
        director.lib = new
        director.skip()
        _feedback["text"] = f"Playlist: {name} ({len(new.tracks)} songs)"
        print(f"playlist → {name} ({len(new.tracks)} songs)")
        try:
            pls.set_current(name)
        except OSError:
            pass

    def _bar():
        """When the playing song's coming bar lines sound (time.monotonic), [] without a bar grid."""
        import bisect
        c = player.clock() if hasattr(player, "clock") else None
        db = (c["track"].downbeats or []) if c is not None else []
        now = time.monotonic()
        i = bisect.bisect_left(db, c["pos"] + 0.03) if db else 0
        return [now + x - c["pos"] for x in db[i:i + 16]]

    def apply_mix():
        if not hasattr(player, "set_trim") or mix["starting"]:
            return
        if mix["focus_muted"] or mix.get("stale"):
            player.set_trim(0.0, FOCUS_FADE_S)
            mix["flags"] = mix["sent"] = None       # 2026-12-12: back from alt-tab nothing had "changed", so it stayed silent
            return
        if _game_music(mix):                          # cutscene / the net restarting: the game's own music plays
            player.set_trim(0.0, CUTSCENE_FADE_S)
            mix["flags"] = mix["sent"] = None       # back in with a normal release when it ends
            return
        # 2026-12-15 user: "zero hard-coded anything" - the only levels set here are speech ducking (and, above, cutscenes,
        # alt-tab and a closed game). No hub level, rests, presence, danger ducks or filters.
        db = 0.0
        story = time.monotonic() < mix["story_until"]
        if mix["dialogue"] or story:
            db = min(db, DUCK_DIALOGUE_DB * (1.0 if story else mix.get("amount", 1.0)))
        if mix["voice"]:
            db = min(db, DUCK_VOICE_DB)
        target = 10 ** (db / 20)
        mix["open"] = target
        flags = (mix["dialogue"] and mix.get("amount", 1.0), story, mix["voice"])
        secs = DUCK_ATTACK_S if target < player.trim else \
            START_FADE_S if time.monotonic() < mix["fade_until"] else DUCK_RELEASE_S
        mix["flags"] = flags
        if mix["sent"] is None or abs(mix["sent"] - target) > 0.005:
            mix["sent"] = target
            player.set_trim(target, secs)

    def _on_mission() -> bool:                 # the hub reports "mission" too
        return state.states.get("music_game_state") == "mission" and state.states.get("music_zone") != "hub"

    from . import viz as viz_mod
    vz, viz_prev = viz_mod.Viz(), {"d": False, "r": False, "s": None}
    from . import ai_strip as ais_mod               # 2026-12-14: the AI strip at the top of the screen (HudElementConductorStrip)
    ais = ais_mod.Strip()
    ais.set_on(False)                      # the mod's HUD switch is off until its volume event says on
    ais_mod.CURRENT = ais
    try:
        ais_mod.hook_player(player, ais)
    except Exception as e:
        print("AI strip: no player hook:", e)

    obsrec = None
    if cfg.get("obs_record"):
        try:
            from .obsrec import MissionRecorder
            obsrec = MissionRecorder(cfg, RECORDINGS, cfg.get("game_process") or "Darktide.exe")
            print("♪ obs: missions will be recorded", flush=True)
        except Exception as e:
            print("obs record off:", e)
    last_intent = None
    from .feed import Feed
    feed = Feed()

    def _feed_to_viz(text):                    # decisions -> in-game list ("Song: X  (why)" / "→ part  (why)")
        t = text[:-1] if "  (" in text and text.endswith(")") else text
        t = t.replace("join: ", "").replace("  (", " · ")
        t = ("NEW SONG: " + t[5:].strip()) if t.startswith("Song:") else ("JUMP " + t) if t.startswith("→") else t
        vz.event(viz_mod.kind_of(text), t)
    feed.on_say = _feed_to_viz
    sight = None                               # what the net foresees (nn/foresee.py), when the net has it
    reflex = None                              # moment accents (reflex.py): config "accents": true, or CONDUCTOR_ACCENTS=1
    if os.environ.get("CONDUCTOR_ACCENTS", "1" if cfg.get("accents") else "0") == "1" and hasattr(player, "accent"):
        from .reflex import Reflex, horde_of
        reflex = Reflex(player, say=lambda n, m: (print(f"♪ moment: {n} -> {m}", flush=True),
                                                  _view_moments.append([round(time.time(), 2), n, m]),
                                                  vz.event("moment", f"{n.upper()}: {m}")),
                        log=lambda n, m, d: (_eval_moment(n, m, d, last_game_t), ais.moment_log(time.monotonic(), m, d)))
        reflex.m.horde = horde_of(profile_path)    # what a horde looks like in this game (reflex.HORDE_COUNT)

        if hasattr(director, "_ask"):
            from .nn.foresee import Sight
            sight = Sight.of(os.environ.get("CONDUCTOR_MODEL") or os.path.join(HERE, "models", "conductor_net.pt"))
            director.sight = sight
            reflex.m.sight = sight if sight is not None and sight.at else None
            director.soft = reflex             # the net director: peaks are left and entered through a drumless stretch

    def _moments_on() -> bool:
        return not (catching_up or not _on_mission() or mix.get("cinematic") or mix.get("stale")
                    or mix.get("focus_muted") or mix.get("disabled"))
    last_status = 0.0
    last_game_check = time.monotonic()
    game_up = smooth.Ask(lambda: _game_running(cfg.get("game_process", "")))   # on the side: tasklist held the loop up
    last_game_t = None
    last_event = None      # monotonic time of the last bridge event (the mod sends one at least every 5 s)
    catching_up = True     # first read replays the log so far; old presses must not re-apply
    try:
        while True:
            now = time.monotonic()
            smooth.tidy(now, bool(mix.get("cinematic") or mix.get("stale") or mix.get("focus_muted") or mix.get("disabled")))
            for ev in tail.poll():
                last_event = now
                if mix.get("stale"):
                    mix["stale"] = False
                    apply_mix()
                if ev.data.get("t") is not None:
                    last_game_t = ev.data.get("t")
                if ev.kind == "user":
                    if not catching_up:
                        _handle_user(ev, player, director, downvotes, playing_list["name"])
                        last_status = 0.0
                elif ev.kind == "focus":
                    mix["focus_muted"] = bool(ev.data.get("muted"))
                    apply_mix()
                elif ev.kind == "duck":
                    if "amount" in ev.data:            # a mod that follows every line itself: how near, and when it ends
                        mix["live_vo"] = True
                        if ev.data["amount"] > 0:      # on the way out the last one holds through DUCK_HOLD_S
                            mix["amount"] = float(ev.data["amount"])
                    for k in ("dialogue", "voice"):
                        if ev.data.get(k):
                            mix[k] = True
                            mix[k + "_off"] = None
                        elif mix[k]:
                            mix[k + "_off"] = now      # release after DUCK_HOLD_S of quiet
                    apply_mix()
                elif ev.kind == "volume":
                    d = ev.data
                    if d.get("direction"):
                        set_direction(d["direction"])
                        last_status = 0.0
                    if d.get("playlist"):           # the mod's choice (also its saved one at start-up)
                        switch_playlist(d["playlist"])
                        last_status = 0.0
                    level = (_taper(d.get("master", 100)) * _taper(d.get("music", 100))
                             * (d.get("level", 80) / 100))
                    mix["redo"] = d.get("redo") is True
                    hud_now = bool(d.get("hud"))
                    if hud_now != mix["hud"]:
                        mix["hud"] = hud_now
                        ais.set_on(hud_now)
                    mix["disabled"] = d.get("enabled") is False   # 2026-12-07: mod off -> silent AND no directing
                    if mix["disabled"]:
                        level = 0.0
                    if hasattr(player, "volume") and abs(getattr(player, "volume") - level) > 1e-3:
                        player.volume = level
                        if level > 0 and not _EVAL and args.events == DEFAULT_EVENT_PATH:    # not the mod being off, not a replay
                            save_volume("game", level)
                        print(f"volume → {level:.2f} (master {d.get('master')}, music {d.get('music')}, level {d.get('level')})")
                elif ev.kind == "cutscene":           # the mod's cinematic-manager check (mid-mission stories)
                    mix["cutscene_mod"] = bool(ev.data.get("on"))
                elif ev.kind == "vo":
                    if not catching_up and not mix.get("live_vo") and str(ev.data.get("category", "")).startswith(STORY_CATS):
                        mix["story_until"] = now + STORY_HOLD_S
                        apply_mix()
                else:
                    state.apply(ev, now)
                    if sight is not None:
                        sight.event(ev.kind, ev.data, now)
                    if reflex is not None:
                        try:
                            reflex.event(ev.kind, ev.data, now, on=_moments_on())
                        except Exception as e:
                            print("moment failed:", repr(e), flush=True)
                    if ev.kind == "game" and ev.data.get("event") == "mission":
                        mix["level_name"] = ev.data.get("name")
            catching_up = False
            if now - last_index[0] > 30:          # folders pasted into data/playlists show up in the dropdown
                last_index[0] = now
                import threading
                threading.Thread(target=_safe_index, daemon=True).start()
                if not _on_mission():              # reading a big playlist costs frames: between missions
                    _load_new_songs()
            if grown["lib"] is not None:
                _take_new_songs()
            while loading["done"]:
                finish_switch()
                last_status = 0.0
            for k in ("dialogue", "voice"):
                off = mix.get(k + "_off")
                if mix[k] and off is not None and now - off >= DUCK_HOLD_S:
                    mix[k] = False
                    mix[k + "_off"] = None
                    apply_mix()
            cine = state.states.get("music_game_state") in CUTSCENE_STATES or bool(mix.get("cutscene_mod"))
            # 2026-12-18 user: the music builds through the victory cutscene and drops on the results screen. Only when the
            # net in charge was trained on it (CONDUCTOR_MISSION_END, net_director.plays_end): victory is no cutscene then.
            vt = False
            if getattr(director, "plays_end", None) is not None:
                try:
                    vt = bool(director.plays_end())
                except Exception:
                    vt = False
            if vt != _status_extra["victory_through"]:
                _status_extra["victory_through"] = vt
                last_status = 0.0                  # tell the bridge now
            if cine and state.states.get("music_game_state") == "victory" and vt:
                cine = False
            story_end = mix["story_until"] and now >= mix["story_until"]
            if cine != mix["cinematic"] or story_end:
                if story_end:
                    mix["story_until"] = 0.0
                mix["cinematic"] = cine
                apply_mix()
            try:                                   # 2026-12-05: in-game decision feed (viz.py -> HudElementConductorViz)
                st_ = getattr(director, "state", None)
                if st_ != viz_prev["s"] and st_ == "boss":
                    vz.event("boss", "MOMENT: boss")
                viz_prev.update(s=st_)
                if mix["hud"]:                      # the game's HUD switch: off = no HUD work at all
                    vz.write()
                    ais.tick(now, player, director, state.params, reflex)
            except Exception as e:
                if not viz_prev.get("err"):
                    print("visualiser failed:", e); viz_prev["err"] = True
            try:                                   # no background ingest while in a mission (fps)
                from . import addlist as _al
                busy_ = state.states.get("music_game_state") in ("mission", "cinematic") and mix.get("level_name") != "hub_ship"
                _al.redo_tick(bool(mix.get("redo")) and not _EVAL and not os.environ.get("CONDUCTOR_PLAYER_VIEW"), busy_,
                              playing_list["name"], now)
                _al.hold(busy_, now)
            except Exception as e:
                print("ingest hold failed:", e)
            if obsrec is not None:
                try:
                    obsrec.tick(now, state.states.get("music_game_state"), "hub" if mix.get("level_name") == "hub_ship" else None,
                                last_game_t)
                except Exception as e:
                    print("obs record failed:", e)
                    obsrec = None

            down, changed = _net_watch(director, mix)
            if changed:
                apply_mix()
                last_status = 0.0
            if now - last_status >= 2.0:
                notes = getattr(director, "notes", None)
                if notes:                          # 2026-12-20: where the net runs (processor / card failed), one line each
                    _say(notes.pop(0))
                _write_status(player.now_playing(), downvotes, idle=down)
                last_status = now
            # 2026-11-21: music kept playing long after the game closed. The mod's events stop at once:
            # 20 s of silence -> fade the music out; the process check then exits within seconds.
            if last_event is not None and not mix.get("stale") and now - last_event > STALE_S:
                mix["stale"] = True
                apply_mix()
            if args.background and now - last_game_check >= 3.0:
                last_game_check = now
                archive_sessions()          # pick up archives from mod reloads mid-session
                if not game_up():
                    print("Game closed; exiting.")
                    file_last_session()
                    break

            if mix.get("disabled"):                 # 2026-12-07 user: disabled in mod options but still "changing" in chat
                time.sleep(0.1)
                continue
            if reflex is not None:
                try:
                    if sight is not None and _moments_on():
                        sight.tick(now)
                    reflex.tick(now, on=_moments_on())
                except Exception as e:
                    print("moment failed:", repr(e), flush=True)
            intent = state.intent(now)
            if intent != last_intent and intent is not None:
                last_intent = intent
            feed.intent(intent, now)
            if hasattr(player, "busy") and player.busy():
                time.sleep(0.05)
                continue                     # mid-switch: the position still belongs to the old song
            prev_track, prev_pos = player.now_playing(), player.position()
            state_before = getattr(director, "state", None)
            snap = _snap(director)
            cue = director.tick(intent, now, prev_pos)
            if cue and cue.action == "play" and (prev_track is None or cue.track.path != prev_track.path) \
                    and downvotes.has(cue.track):
                # last line of defence: a downvoted song never starts. The net's last move goes back as it was, and it
                # is asked to leave the playing song again if that is downvoted too (logged once per song)
                if _dropped.get(cue.track.title) is None:
                    _dropped[cue.track.title] = now
                    print(f"downvoted song blocked: {cue.track.title}", flush=True)
                try:
                    _restore(director, snap)
                    if prev_track is not None and downvotes.has(prev_track):
                        _leave_song(director)                            # the leave stays pending and retries
                except Exception as e:
                    print("downvote resync failed:", e, flush=True)
                cue = None
            if cue:
                feed.cue(cue)
                if _EVAL:
                    _eval_cue(cue, director, player.now_playing(), last_game_t)
                player.play(cue)
                if mix["starting"]:
                    mix["starting"], mix["fade_until"], mix["sent"] = False, now + START_FADE_S, None
                    apply_mix()
                if _VIEW:
                    _view_cues.append(_cue_view(cue, prev_track, prev_pos))
                try:
                    from . import changelog
                    changelog.record(cue, prev_track, prev_pos, last_game_t, getattr(director, "state", None),
                                     prev_state=state_before)
                except Exception as e:
                    print("change log failed:", e)
            if _EVAL and now - _eval_t[0] >= 0.1:
                _eval_t[0] = now
                _eval_row(state, player, intent, last_game_t)
            if _VIEW and hasattr(player, "snapshot") and time.time() - _view_t[0] >= 0.25:
                _view_t[0] = time.time()
                _view_write(player, _view_cues)
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        if obsrec is not None:
            try:
                obsrec.close()
            except Exception:
                pass
        player.close()
        try:
            os.remove(STATUS_PATH)   # tells the bridge the app isn't running → game music returns
        except OSError:
            pass
        lock.close()
