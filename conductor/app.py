"""The long-running Conductor app: started by the game mod (or by hand), plays until the game exits.

Lifecycle
  * single instance (a localhost socket acts as the lock): a second launch exits immediately
  * settings come from config.json next to the package, so the mod needs no arguments
  * writes %TEMP%\\conductor_status.txt every couple of seconds:
        line 1 now-playing title, line 2 its rating, line 3 unix time (heartbeat)
    the bridge uses the heartbeat to know the app is alive (and only then mutes game music)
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

from .director import Director
from .events import DEFAULT_EVENT_PATH, FileTail
from .library import Library
from .profile import GameState, Profile
from .ratings import BAN, LIKE, NEUTRAL, Ratings

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(HERE, "config.json")
STATUS_PATH = os.path.join(os.environ.get("TEMP", "/tmp"), "conductor_status.txt")
LOCK_PORT = 47613

# Vanilla-style mixing. dB below normal while something important is being said.
DUCK_DIALOGUE_DB = -9.0     # 2026-12-01 user: -4 dB under the mission giver was too little to hear
DUCK_VOICE_DB = -8.0
# 2026-12-01 user: duck under story speech too (announcer, conversations, NPCs), not combat barks.
# The mod sends one "vo" event when a line starts, with no length: duck for STORY_HOLD_S after the last one.
STORY_CATS = ("vox_", "conversations_", "npc_", "mission_giver")
STORY_HOLD_S = 4.5
DUCK_CINEMATIC_DB = -16.0   # cutscenes: music almost out of the way
# 2026-12-01 user: lower the music when no enemies are around. presence 0 (nobody near) .. 1 (in a fight)
PRESENCE_MIN_DB = -5.0      # level with nobody near
PRESENCE_TONE = 0.7         # how much of the soft high-cut with nobody near (0 = none)
PRESENCE_UP_S, PRESENCE_DOWN_S = 1.5, 6.0
# 2026-12-02 user: the music covered the game's hit warnings. Fights: cut the warning band a little;
# a special/monster showing up: duck and cut it hard for a few seconds (their spawn/attack cues).
COMBAT_SCOOP = 0.45          # ~-5 dB at 2.7 kHz
DANGER_DB, DANGER_SCOOP, DANGER_HOLD_S = -6.0, 0.7, 3.5
# 2026-12-03 micro-lulls (user: "react to the micro moments" in a horde): you've just cut down the crowd around you
# (within 20 m down to <= 30 % of its 10 s peak, peak >= 8, kills in the last 5 s) -> strip the song to drums + bass
# at once; when the next wave closes in, the rest comes back over ~4 s. 40-70 of these an hour, median 10-12 s.
LULL_PEAK, LULL_FRAC, LULL_FLOOR, LULL_KILLS = 15.0, 0.3, 3.0, 3.0   # peak 8 -> 15 (2026-12-05 ratings: 13->3 wrong)
LULL_ETA = 5.0    # 2026-12-05: not when the next 5 are < 5 s out (21->6, wave 1 s later: "too calm")
LULL_LEFT = 9.0                                                      # never a lull with 10+ still near (70->13 wrong)
LULL_DUCK, LULL_IN_S, LULL_OUT_S, LULL_MIN_S, LULL_MAX_S = 0.15, 0.5, 4.0, 2.0, 25.0
# 2026-12-01 user: "it's relentless". The game's own score is silent 54% of a mission (only hordes, bosses and
# objective events have music; missions start silent ~86 s). Conductor rests too, less often: calm, nobody near.
REST_AFTER_CALM_S = 40.0     # calm this long, nobody near -> the music fades out
REST_QUIET = 0.15            # presence below this counts as "nobody near"
REST_BACK = 0.4              # enemies closing in (presence) -> the music swells back
REST_MAX_S = (90.0, 120.0)   # never silent longer than this (random in range)
REST_START_MAX_S = 60.0      # mission start: silent until the first action or this long
REST_GAP_S = 60.0            # at least this much music between rests
REST_OUT_S = 5.0             # fade out
DUCK_ATTACK_S = 0.12
DUCK_RELEASE_S = 0.6
FOCUS_FADE_S = 0.25
DUCK_HOLD_S = 1.5        # the mission-giver flag drops out between words; stay ducked through gaps
RATING_WORD = {LIKE: "liked", NEUTRAL: "neutral", BAN: "banned"}

DEFAULT_CONFIG = {
    "music": "",              # none until a playlist is added
    "profile": os.path.join(HERE, "profiles", "darktide.json"),
    "game_process": "Darktide.exe",
    "player": "local",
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
KEEP_RECORDINGS = 30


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
    for old in auto[:-KEEP_RECORDINGS]:
        try:
            os.remove(old)
        except OSError:
            pass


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


def _taper(slider: float) -> float:
    """Game volume sliders are perceptual, not linear. A square-law taper maps 50 % to about
    -12 dB (a cubic one, tried first, made 50 % far too quiet: -18 dB)."""
    v = max(0.0, min(1.0, slider / 100))
    return v ** 2


_feedback = {"id": 0, "text": ""}     # last confirmed user action, shown in game chat by the bridge


def _write_status(track, ratings: Ratings) -> None:
    """line 1 title, 2 rating, 3 heartbeat (unix), 4 '<id>|<feedback text>' for the game chat."""
    try:
        tmp = STATUS_PATH + ".tmp"
        title = track.title if track else ""
        rating = ratings.get(track.path) if track else 0
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(f"{title}\n{rating}\n{int(time.time())}\n{_feedback['id']}|{_feedback['text']}\n")
        os.replace(tmp, STATUS_PATH)
    except OSError:
        pass


def _handle_user(ev, player, director, ratings: Ratings) -> None:
    if ev.data.get("action") in ("rate_change", "rate_timing"):   # 👍/👎 the last change's join / its timing
        from . import changelog
        v = 1 if (ev.data.get("value") or 0) > 0 else -1
        msg = (changelog.rate if ev.data["action"] == "rate_change" else changelog.rate_timing)(v, ev.data.get("t"))
        print("★ " + msg, flush=True)
        _feedback["id"] += 1
        _feedback["text"] = msg
        return
    if ev.data.get("action") == "add_playlist":                  # mod options text field (2026-11-22)
        from . import addlist
        url = str(ev.data.get("url") or "").strip()
        if "spotify.com" not in url and not url.startswith("spotify:") and not addlist.is_youtube(url):
            msg = "That isn't a Spotify or YouTube Music playlist link"
        else:
            msg = "Adding the playlist - progress shows on screen" if addlist.start(url) else "Already adding a playlist"
        print("★ " + msg, url, flush=True)
        _feedback["id"] += 1
        _feedback["text"] = msg
        return
    if ev.data.get("action") != "rate":
        return
    value = ev.data.get("value")
    track = player.now_playing() or director.track
    if track is None or value not in (LIKE, BAN):
        return
    new = ratings.rate(track.path, track.title, value)
    print(f"★ {RATING_WORD[new]}: {track.title}")
    word = {LIKE: "Liked", NEUTRAL: "Back to neutral", BAN: "Banned, skipping"}[new]
    _feedback["id"] += 1
    _feedback["text"] = f"{word}: {track.title}"
    if new == BAN:
        director.skip()


STALE_S = 20.0         # seconds without any event from the game mod = the game is gone (or hung): fade out
STINGER_EVENTS = {"knocked_down": ("downed", 0.92), "dead": ("died", 0.88)}   # event, music level under it (≈ no duck)
_last_player_state = {"v": None}


def _player_event(value, player, director, feed, cfg) -> None:
    """You got downed / died: play the current song's own dramatic moment over the music."""
    prev, _last_player_state["v"] = _last_player_state["v"], value
    if value == prev or value not in STINGER_EVENTS or not hasattr(player, "stinger"):
        return
    event, duck = STINGER_EVENTS[value]
    track = player.now_playing() or director.track
    if track is None:
        return
    from .stingers import load as load_stingers
    bank = load_stingers(track.path)
    st = bank.get(event) or bank.get("died" if event == "downed" else "downed")   # a song's other stinger stands in
    try:                                    # your own pick (e.g. Miasma ~97 s) wins for every song
        user = json.load(open(os.path.join(HERE, "cache", "stingers", "user.json"), encoding="utf-8")).get("global", {})
        if user.get(event) and os.path.exists(user[event]):
            st = {"file": user[event]}
    except (OSError, ValueError):
        pass
    if st and st.get("file") and not cfg.get("rejected", {}).get(f"{track.path}|{event}")             and player.stinger(st["file"], duck=duck):
        feed.say(f"{'Downed' if event == 'downed' else 'Died'}: stinger from {track.title}")
    else:
        player.stinger_duck_only = True
        feed.say(f"{'Downed' if event == 'downed' else 'Died'} (this song has no stinger)")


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


def run(args) -> None:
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
    if args.background and cfg.get("obs_record") and not os.environ.get("CONDUCTOR_DETACHED"):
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
    ratings = Ratings(os.path.join(args.cache, "ratings.json"))
    from .states import StateDirector
    director = (Director(lib, ratings=ratings) if os.environ.get("CONDUCTOR_LEGACY")
                else StateDirector(lib, ratings=ratings))
    livecritic = None
    def _warm():                    # 2026-11-28: the first change ran 6 s late loading these
        try:
            from . import ab as _ab, policy as _pol
            _ab._taste_model(); _pol.current()
        except Exception as e:
            print('warm-up skipped:', e, flush=True)
    import threading as _th
    _th.Thread(target=_warm, daemon=True).start()
    if (cfg.get("live_critic") or os.environ.get("CONDUCTOR_LIVE_CRITIC") == "1") and isinstance(director, StateDirector):
        try:                                    # 2026-11-23: listens to likely changes ahead of time (GPU, own process)
            from .livecritic import LiveCritic
            livecritic = LiveCritic()
            director.livecritic, director.music = livecritic, music
            print("live critic: starting", flush=True)
        except Exception as e:
            print("live critic unavailable:", e, flush=True)

    if player_kind == "local":
        from .players import LocalPlayer
        player = LocalPlayer(volume=args.volume if args.volume is not None else 0.8)
    elif player_kind == "spotify":
        from .players import SpotifyPlayer
        player = SpotifyPlayer(client_id=args.client_id or os.environ["SPOTIFY_CLIENT_ID"],
                               cache_path=os.path.join(args.cache, ".spotify_token"))
    else:
        from .players import NullPlayer
        player = NullPlayer()

    tail = FileTail(args.events)
    banned = sum(1 for _, v in ratings.items() if v["rating"] == BAN)
    print(f"Conductor: {len(lib.tracks)} tracks from {music}, profile '{profile.game}'")
    print(f"  ratings: {len(ratings.items()) - banned} liked, {banned} banned; listening on {args.events}")

    mix = {"focus_muted": False, "dialogue": False, "voice": False, "story_until": 0.0, "cinematic": False,
           "presence": 1.0, "flags": None, "sent": None}
    playing_list = {"name": current}
    base_tune = dict(director.tune.__dict__)
    direction = {"name": "conductor"}

    def set_direction(name: str) -> None:
        nonlocal state, profile
        if name == direction["name"]:
            return
        new = Profile.load(profile_path, name)
        ns = GameState(new)
        ns.states, ns.params = state.states, state.params      # keep what the game already told us
        state, profile = ns, new
        for k, v in base_tune.items():
            setattr(director.tune, k, v)
        for k, v in new.tuning.items():
            setattr(director.tune, k, v)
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
        if total == 0 or ready >= total or processed_try.get(folder) == total:
            return
        processed_try[folder] = total
        from . import addlist
        ok = addlist.start("local:" + folder)
        _feedback["id"] += 1
        _feedback["text"] = (f"Processing {name}: {total - ready} new songs - progress shows on screen" if ok
                             else "Already processing a playlist - pick it again when that's done")
        print("*", _feedback["text"], flush=True)

    def _safe_index() -> None:
        try:
            pls.write_index()
        except Exception as e:
            print("playlists.txt:", e)

    last_index = [time.monotonic()]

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
        director.lib = new
        if livecritic is not None:
            director.music = pls.all_playlists().get(name, getattr(director, "music", None))
        director.skip()
        _feedback["text"] = f"Playlist: {name} ({len(new.tracks)} songs)"
        print(f"playlist → {name} ({len(new.tracks)} songs)")
        try:
            pls.set_current(name)
        except OSError:
            pass

    def apply_mix():
        if not hasattr(player, "set_trim"):
            return
        if mix["focus_muted"] or mix.get("stale"):
            player.set_trim(0.0, FOCUS_FADE_S)
            return
        db = 0.0
        resting = bool(mix.get("rest"))
        story = time.monotonic() < mix["story_until"]
        if mix["dialogue"] or story:
            db = min(db, DUCK_DIALOGUE_DB)
        if mix["voice"]:
            db = min(db, DUCK_VOICE_DB)
        if mix["cinematic"]:
            db = min(db, DUCK_CINEMATIC_DB)
        danger = time.monotonic() < mix.get("danger_until", 0.0)
        if danger:
            db = min(db, DANGER_DB)
        p = mix["presence"]
        target = 10 ** ((db + PRESENCE_MIN_DB * (1 - p)) / 20)
        mix["open"] = target                      # the level without the rest (the player jumps to it on a switch)
        if resting:
            target = 0.0
        flags = (mix["dialogue"], story, mix["voice"], mix["cinematic"], resting, danger)
        if mix["flags"] is not None and flags[4] != mix["flags"][4]:
            secs = mix.get("rest_secs", REST_OUT_S)   # the rest starting / ending
        elif flags != mix["flags"]:               # a duck starting / ending: fast
            secs = DUCK_ATTACK_S if target < player.trim else DUCK_RELEASE_S
        else:                                     # only the enemies moved: slow
            secs = PRESENCE_DOWN_S if target < player.trim else PRESENCE_UP_S
        mix["flags"] = flags
        if mix["sent"] is None or abs(mix["sent"] - target) > 0.005 or secs in (DUCK_ATTACK_S, DUCK_RELEASE_S):
            mix["sent"] = target
            player.set_trim(target, secs)
        if hasattr(player, "set_tone"):
            player.set_tone(PRESENCE_TONE * max(0.0, 1 - p / 0.5), PRESENCE_UP_S if p > 0.5 else PRESENCE_DOWN_S)
        if hasattr(player, "set_scoop"):
            fight = state.states.get("music_combat") not in (None, "None") or p >= 0.75
            player.set_scoop(DANGER_SCOOP if danger else COMBAT_SCOOP if fight else 0.0, 0.1 if danger else 1.5)

    import random as _random
    rest = {"mission": False, "until": 0.0, "wait": None, "last_end": -1e9, "since": 0.0}

    def rest_start(now, max_s, why):
        mix["rest"], mix["rest_secs"] = True, REST_OUT_S
        rest.update(until=now + max_s, wait=None, since=now)
        apply_mix()
        print(f"♪ rest: the music fades out ({why}; back on the next action, or within {max_s:.0f} s)", flush=True)

    def _can_fight(t):
        from .states import role_of
        return t is None or (not getattr(t, "chill", False)
                             and any(role_of(s) in ("skirmish", "horde", "peak") for s in t.segments))

    def rest_end(now, secs, why):
        mix["rest"], mix["rest_secs"] = False, secs
        rest.update(wait=None, last_end=now)
        if hasattr(player, "rest_release"):
            player.rest_release = None
        apply_mix()
        print(f"♪ rest over after {now - rest['since']:.0f} s: {why}", flush=True)

    def rest_tick(now, p):
        st = getattr(director, "state", None)
        in_mission = state.states.get("music_game_state") == "mission"
        event = state.states.get("music_objective") not in (None, "None", "none")
        if not in_mission:
            rest["mission"] = False
            if mix.get("rest"):
                rest_end(now, 2.0, "left the mission")
            return
        if not rest["mission"]:                   # just dropped in: start silent, like the game
            rest["mission"] = True
            if st in (None, "calm") and not event and presence() < REST_QUIET:   # raw: the eased value is still 1 from the menus
                rest_start(now, REST_START_MAX_S, "mission start")
            return
        if mix.get("rest"):
            sw = getattr(player, "switches", 0)
            if rest["wait"] is not None:
                if sw != rest["wait"][0] or now > rest["wait"][1]:
                    rest_end(now, 0.05 if sw != rest["wait"][0] else 0.3, f"{st} - in with the change")
            elif st in ("fight", "horde", "boss"):
                rest["wait"] = (sw, now + 3.0)    # back exactly when the director's change starts
                player.rest_release = (mix.get("open", 1.0), 0.05)
            elif event:
                rest_end(now, 2.0, "objective event")
            elif ((st == "build" or p >= REST_BACK) and now - rest["since"] >= 8.0   # no fade out-and-straight-back
                  and _can_fight(getattr(director, "track", None))):
                # 2026-12-05 ratings: fading a soothing song back in as enemies arrive = "wrong song" every time.
                # A song with no fight part stays silent until the fight's change brings a new song in.
                rest_end(now, 3.0, "enemies closing in")
            elif now >= rest["until"]:
                rest_end(now, 6.0, "long enough")
            return
        if (st == "calm" and not event and now - getattr(director, "state_since", now) >= REST_AFTER_CALM_S
                and p < REST_QUIET and now - rest["last_end"] >= REST_GAP_S):
            rest_start(now, _random.uniform(*REST_MAX_S), "calm, nobody near")

    import collections as _col
    lull = {"on": False, "since": 0.0, "peak": 0.0, "hist": _col.deque()}
    from . import viz as viz_mod
    vz, viz_prev = viz_mod.Viz(), {"d": False, "r": False, "s": None}

    def lull_tick(now):
        """Micro-lulls inside a fight: strip to drums + bass when you've cleared the crowd, build back as it returns."""
        if not hasattr(player, "set_melody") or not cfg.get("micro_lulls", True):
            return
        g = state.params.get
        f20 = g("foe_20")
        if not isinstance(f20, (int, float)):
            return
        h = lull["hist"]
        h.append((now, float(f20)))
        while h and h[0][0] < now - 10.0:
            h.popleft()
        st = getattr(director, "state", None)
        fighting = st in ("fight", "horde") and not mix.get("rest")
        if not lull["on"]:
            peak = max(v for _, v in h)
            if (fighting and peak >= LULL_PEAK and f20 <= min(LULL_LEFT, max(LULL_FLOOR, LULL_FRAC * peak))
                    and float(g("kills_5s", 0) or 0) >= LULL_KILLS and player.melody_ready()
                    and float(g("eta_5", 99) or 99) > LULL_ETA):
                lull.update(on=True, since=now, peak=peak)
                player.set_melody(LULL_DUCK, LULL_IN_S)
                print(f"♪ micro-lull: cleared {peak:.0f} -> {f20:.0f} enemies within 20 m: drums + bass only", flush=True)
        else:
            back = (f20 >= max(5.0, 0.5 * lull["peak"]) or float(g("eta_5", 99) or 99) <= 3.0
                    or not fighting or now - lull["since"] >= LULL_MAX_S)
            if back and (now - lull["since"] >= LULL_MIN_S or not fighting):
                lull["on"] = False
                player.set_melody(1.0, LULL_OUT_S if fighting else 1.0)
                print(f"♪ micro-lull over after {now - lull['since']:.0f} s ({f20:.0f} enemies near): full song back", flush=True)

    def presence() -> float:
        """0 = no enemies anywhere near, 1 = in the thick of it (mission only; elsewhere 1 = untouched)."""
        if state.states.get("music_game_state") != "mission":
            return 1.0
        g = state.params.get
        cl = lambda x: max(0.0, min(1.0, x))
        p = max(cl(g("foe_20", 0) / 12), cl((25 - g("foe_nearest", 999)) / 20),
                cl((12 - g("eta_5", 99)) / 10), cl(g("foe_40", 0) / 35))
        if state.states.get("music_combat") not in (None, "None"):
            p = max(p, 0.75)
        return p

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
    stinger_cfg = {}
    try:
        stinger_cfg = json.load(open(os.path.join(args.cache, "stingers", "review.json"), encoding="utf-8"))
    except (OSError, ValueError):
        pass
    last_status = 0.0
    last_game_check = time.monotonic()
    last_game_t = None
    last_event = None      # monotonic time of the last bridge event (the mod sends one at least every 5 s)
    catching_up = True     # first read replays the log so far; old presses must not re-apply
    try:
        while True:
            now = time.monotonic()
            for ev in tail.poll():
                last_event = now
                if mix.get("stale"):
                    mix["stale"] = False
                    apply_mix()
                if ev.data.get("t") is not None:
                    last_game_t = ev.data.get("t")
                if ev.kind == "user":
                    if not catching_up:
                        _handle_user(ev, player, director, ratings)
                        last_status = 0.0
                elif ev.kind == "focus":
                    mix["focus_muted"] = bool(ev.data.get("muted"))
                    apply_mix()
                elif ev.kind == "duck":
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
                             * (d.get("level", 100) / 100))
                    mix["disabled"] = d.get("enabled") is False   # 2026-12-07: mod off -> silent AND no directing
                    if mix["disabled"]:
                        level = 0.0
                    if hasattr(player, "volume") and abs(getattr(player, "volume") - level) > 1e-3:
                        player.volume = level
                        print(f"volume → {level:.2f} (master {d.get('master')}, music {d.get('music')}, level {d.get('level')})")
                elif ev.kind == "vo":
                    if not catching_up and str(ev.data.get("category", "")).startswith(STORY_CATS):
                        mix["story_until"] = now + STORY_HOLD_S
                        apply_mix()
                else:
                    if ev.kind == "state" and ev.data.get("group") == "player_state" and not catching_up:
                        _player_event(ev.data.get("value"), player, director, feed, stinger_cfg)
                    state.apply(ev, now)
                    if ev.kind == "game" and ev.data.get("event") == "mission":
                        mix["level_name"] = ev.data.get("name")
                    if (ev.kind == "game" and ev.data.get("event") == "enemy_near" and not catching_up
                            and ev.data.get("kind") in ("special", "monster") and (ev.data.get("dist") or 0) <= 60):
                        mix["danger_until"] = time.monotonic() + DANGER_HOLD_S
                        apply_mix()
            catching_up = False
            if now - last_index[0] > 30:          # folders pasted into data/playlists show up in the dropdown
                last_index[0] = now
                import threading
                threading.Thread(target=_safe_index, daemon=True).start()
            while loading["done"]:
                finish_switch()
                last_status = 0.0
            for k in ("dialogue", "voice"):
                off = mix.get(k + "_off")
                if mix[k] and off is not None and now - off >= DUCK_HOLD_S:
                    mix[k] = False
                    mix[k + "_off"] = None
                    apply_mix()
            cine = state.states.get("music_game_state") == "cinematic"
            p_now = presence()
            p_now = p_now if p_now > mix["presence"] else max(p_now, mix["presence"] - 0.01)   # ease down over ~10 s, not flicker
            story_end = mix["story_until"] and now >= mix["story_until"]
            if mix.get("danger_until") and time.monotonic() >= mix["danger_until"]:
                mix["danger_until"] = 0.0
                apply_mix()
            if cine != mix["cinematic"] or abs(p_now - mix["presence"]) > 0.02 or story_end:
                if story_end:
                    mix["story_until"] = 0.0
                mix["cinematic"], mix["presence"] = cine, p_now
                apply_mix()
            try:
                lull_tick(now)
            except Exception as e:
                print("micro-lull failed:", e)
            try:
                rest_tick(now, mix["presence"])
            except Exception as e:
                print("rest failed:", e)
                mix["rest"] = False
            try:                                   # 2026-12-05: in-game decision feed (viz.py -> HudElementConductorViz)
                if viz_prev["d"] != lull["on"]:
                    vz.event("remix" if lull["on"] else "back",
                             "REMIX: drums + bass only (crowd cleared)" if lull["on"] else "REMIX OFF: full song back")
                if viz_prev["r"] != bool(mix.get("rest")):
                    vz.event("rest" if mix.get("rest") else "back",
                             "SILENT: resting the music" if mix.get("rest") else "MUSIC BACK IN")
                st_ = getattr(director, "state", None)
                if st_ != viz_prev["s"] and st_ == "boss":
                    vz.event("boss", "MOMENT: boss")
                viz_prev.update(d=lull["on"], r=bool(mix.get("rest")), s=st_)
                vz.write()
            except Exception as e:
                if not viz_prev.get("err"):
                    print("visualiser failed:", e); viz_prev["err"] = True
            try:                                   # no background ingest while in a mission (fps)
                from . import addlist as _al
                _al.hold(state.states.get("music_game_state") in ("mission", "cinematic")
                         and mix.get("level_name") != "hub_ship", now)
            except Exception as e:
                print("ingest hold failed:", e)
            if obsrec is not None:
                try:
                    obsrec.tick(now, state.states.get("music_game_state"), "hub" if mix.get("level_name") == "hub_ship" else None,
                                last_game_t)
                except Exception as e:
                    print("obs record failed:", e)
                    obsrec = None

            if now - last_status >= 2.0:
                _write_status(player.now_playing(), ratings)
                last_status = now
            # 2026-11-21: music kept playing long after the game closed. The mod's events stop at once:
            # 20 s of silence -> fade the music out; the process check then exits within seconds.
            if last_event is not None and not mix.get("stale") and now - last_event > STALE_S:
                mix["stale"] = True
                apply_mix()
            if args.background and now - last_game_check >= 3.0:
                last_game_check = now
                archive_sessions()          # pick up archives from mod reloads mid-session
                if not _game_running(cfg.get("game_process", "")):
                    print("Game closed; exiting.")
                    break

            if mix.get("disabled"):                 # 2026-12-07 user: disabled in mod options but still "changing" in chat
                time.sleep(0.1)
                continue
            intent = state.intent(now)
            if intent != last_intent and intent is not None:
                last_intent = intent
            feed.intent(intent, now)
            if hasattr(player, "busy") and player.busy():
                time.sleep(0.05)
                continue                     # mid-switch: the position still belongs to the old song
            prev_track, prev_pos = player.now_playing() or director.track, player.position()
            state_before = getattr(director, "state", None)
            cue = director.tick(intent, now, prev_pos)
            if cue:
                feed.cue(cue)
                player.play(cue)
                try:
                    from . import changelog
                    changelog.record(cue, prev_track, prev_pos, last_game_t, getattr(director, "state", None),
                                     prev_state=state_before)
                except Exception as e:
                    print("change log failed:", e)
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
        if livecritic is not None:
            livecritic.close()
        try:
            os.remove(STATUS_PATH)   # tells the bridge the app isn't running → game music returns
        except OSError:
            pass
        lock.close()
