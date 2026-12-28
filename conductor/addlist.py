"""Add a Spotify playlist from inside the game (mod options -> "Add playlist" text field).

    python -m conductor.addlist <spotify playlist url>

spotDL downloads it into the mod's data folder, then the usual ingest gets every song ready.
Progress goes to %TEMP%/conductor_addlist.txt, one line the mod reads for its on-screen bar:

    <fraction 0-1>|<what it's doing>|<running|done|error>|<playlist name>

When it's done the mod switches to the new playlist (the app confirms it in chat).
"""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = __import__("conductor.playlists", fromlist=["DATA"]).DATA     # where playlists are downloaded to
PROGRESS = os.path.join(os.environ.get("TEMP", "/tmp"), "conductor_addlist.txt")
NOWIN = 0x08000000 if os.name == "nt" else 0
AUDIO = (".mp3", ".m4a", ".flac", ".ogg", ".opus", ".wav")
# share of the bar each stage gets
STAGES = {"list": (0.0, 0.03), "download": (0.03, 0.35), "analysis": (0.35, 0.55), "gpu": (0.55, 0.85),
          "merge": (0.85, 0.95), "net": (0.95, 1.0)}


def report(frac: float, text: str, state: str = "running", name: str = "") -> None:
    try:
        tmp = PROGRESS + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(f"{max(0.0, min(1.0, frac)):.3f}|{text.replace('|', '/')}|{state}|{name}\n")
        os.replace(tmp, PROGRESS)
    except OSError:
        pass
    print(time.strftime("%H:%M:%S"), f"{frac:5.1%}", text, flush=True)


def stage(key: str, k: float, n: float, text: str, name: str = "") -> None:
    a, b = STAGES[key]
    report(a + (b - a) * (k / n if n else 0.0), text, name=name)


def _safe(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*]', "_", name).strip(" .") or time.strftime("Playlist %Y-%m-%d %H%M")


def _songs(folder: str) -> int:
    from .playlist_sync import read_links
    return sum(1 for p in glob.glob(os.path.join(folder, "*")) if p.lower().endswith(AUDIO)) + \
        sum(1 for p in read_links(folder) if os.path.exists(p))


def _sync(url: str, youtube: bool):
    """Read the track list and fetch only what's missing (playlist_sync). Returns (folder, urls to download,
    playlist name) or None to fall back to downloading the whole playlist."""
    from . import playlist_sync as PS
    report(0.0, "Reading the playlist")
    try:
        name, tracks = PS.youtube_tracks(url) if youtube else PS.spotify_tracks(url)
    except Exception as e:
        print("track list:", repr(e)[:200], flush=True)
        return None
    if not tracks:
        return None
    name = _safe(name or ("YouTube playlist" if youtube else "Spotify playlist"))
    folder = os.path.join(DATA, name)
    os.makedirs(folder, exist_ok=True)
    p = PS.plan(tracks, folder)
    if p["link"]:
        PS.write_links(folder, p["link"])
    msg = (f"{name}: {len(tracks)} songs - {len(p['have'])} already here, {len(p['link'])} from your other "
           f"playlists, {len(p['download'])} to download")
    report(0.03, msg, name=name)
    _sync.tracks = tracks
    return folder, p["download"], name, len(tracks)


def is_youtube(url: str) -> bool:
    return bool(re.search(r"(^|//|\.)(music\.)?youtube\.com/|youtu\.be/", url))


def _ytm_download(url: str, only: list | None = None, folder: str | None = None, total: int | None = None):
    """YouTube Music (or YouTube) playlist -> DATA/<playlist title>/<artist> - <title>.mp3 via yt-dlp.
    only: just these video URLs (the ones playlist_sync found missing). Returns the folder, or None."""
    import yt_dlp
    if folder is None:
        report(0.0, "Reading the YouTube Music playlist")
        try:
            with yt_dlp.YoutubeDL({"quiet": True, "extract_flat": "in_playlist", "skip_download": True}) as y:
                info = y.extract_info(url, download=False)
        except Exception as e:
            report(0.0, f"Couldn't read that YouTube link ({str(e)[:80]})", "error")
            return None
        title = _safe((info.get("title") or "").replace("Album - ", "") or "YouTube playlist")
        total = len(info.get("entries") or []) or 1
        folder = os.path.join(DATA, title)
    title = os.path.basename(folder)
    total = total or 1
    os.makedirs(folder, exist_ok=True)
    st = {"done": 0}

    def hook(d):
        if d.get("status") == "finished":
            st["done"] += 1
            stage("download", st["done"], total, f"{title}: downloading {st['done']}/{total}", title)

    opts = {
        "format": "bestaudio/best", "quiet": True, "no_warnings": True, "ignoreerrors": True,
        # artist from YouTube Music's metadata; else the channel ("Artist - Topic" cleaned below)
        "outtmpl": os.path.join(folder, "%(artist,creator,uploader)s - %(track,title)s.%(ext)s"),
        "download_archive": os.path.join(folder, ".downloaded.txt"),   # re-adding only fetches what's new
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "mp3", "preferredquality": "0"},
                           {"key": "FFmpegMetadata"}],
        "progress_hooks": [hook], "noprogress": True,
    }
    stage("download", 0, total, f"{title}: downloading 0/{total}", title)
    try:
        with yt_dlp.YoutubeDL(opts) as y:
            y.download(only or [url])
    except Exception as e:
        print("yt-dlp:", e)
    for p in glob.glob(os.path.join(folder, "*")):       # "Artist - Topic - Song" -> "Artist - Song"
        b = os.path.basename(p)
        nb = re.sub(r" - Topic(?= - )", "", b)
        if nb != b and not os.path.exists(os.path.join(folder, nb)):
            os.replace(p, os.path.join(folder, nb))
    return folder if _songs(folder) else None


def process_folder(f: str, missing: int = 0) -> int:
    """Get every song in an existing folder ready (local files pasted in, or a finished download).
    missing: songs of the playlist that couldn't be downloaded, for the closing message."""
    name = os.path.basename(os.path.normpath(f))
    from . import ingest
    from .playlists import all_playlists
    for n, d in all_playlists().items():              # keep the dropdown's name for this folder
        if os.path.normcase(os.path.normpath(d)) == os.path.normcase(os.path.normpath(f)):
            name = n

    def prog(key, k, n, text):
        stage(key, k, n, f"{name}: {text}", name)

    ingest.ingest(f, name=name, progress=prog)
    from .playlists import counts, write_index
    ready, tot = counts(f)
    try:
        write_index()
    except Exception:
        pass
    if ready == 0:
        report(1.0, f"{name}: processing failed - see the app log", "error", name)
        return 1
    bad = ([f"{missing} not found"] if missing > 0 else []) + \
        ([f"{tot - ready} couldn't be processed"] if tot > ready else [])
    report(1.0, f"{name}: ready - {ready} songs" + (f" ({', '.join(bad)})" if bad else ""), "done", name)
    return 0


def _app_alive() -> bool:
    """Is the app that started this job still running? (True when it isn't known)"""
    pid = os.environ.get("CONDUCTOR_APP_PID")
    try:
        import psutil
        return not pid or psutil.pid_exists(int(pid))
    except (ImportError, ValueError):
        return True


def redo_songs(first: str) -> int:
    """Split the songs processed before again with the better splitter (mod option; off by default): the playlist playing
    now first, then the others. A mission stops it (hold) and it carries on afterwards: every song is finished on its own."""
    from . import ingest, splitter
    from .playlists import all_playlists
    lists_ = all_playlists()
    folders = [lists_[n] for n in sorted(lists_, key=lambda n: n != first)]
    todo = splitter.pending(folders)
    if not todo:
        return 0
    report(0.0, f"Splitting {len(todo)} songs again - it stops while you're in a mission")
    p = subprocess.Popen([ingest.VENV_PY, "-W", "ignore", "-m", "conductor.splitter", *folders], cwd=HERE,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                         creationflags=NOWIN, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    t0, res = time.time(), None
    for line in p.stdout:
        line = line.rstrip()
        m = re.match(r"\[(\d+)/(\d+)\]", line)
        if m:
            k, n = int(m.group(1)), int(m.group(2))
            report(k / n, f"Splitting songs again {k}/{n} - {ingest._eta((time.time() - t0) / k * (n - k))}")
        elif line.startswith("DONE "):
            res = json.loads(line[5:])
        elif line.startswith("Downloading"):
            report(0.0, line)
        if line:
            print(line, flush=True)
        if not _app_alive():                                # the game was closed: no work behind the player's back
            p.kill()
            report(1.0, "Splitting songs again: stopped for now", "done")
            return 0
    p.wait()
    if res is None:
        report(1.0, "Splitting songs again stopped with an error - see cache/addlist.log", "error")
        return 1
    if res["why"]:
        report(1.0, f"Songs not split again: {res['why']}. {res['left']} left - it tries again at the next game start", "error")
        return 1
    kept = f", {res['thin']} kept as they were (their bass came out thin)" if res["thin"] else ""
    bad = f", {res['failed']} failed" if res["failed"] else ""
    heard = ". You hear them from the next game start" if res["better"] else ""
    report(1.0, f"{res['better']} songs split again{kept}{bad}{heard}", "done")
    return 0


def main(url: str) -> int:
    url = url.strip()
    if url.startswith("redo:"):
        return redo_songs(url[5:])
    if url.startswith("local:"):
        return process_folder(url[6:])
    if is_youtube(url):
        s = _sync(url, youtube=True)
        if s is not None:
            folder, todo, name, total = s
            had = _songs(folder)
            if todo:
                f = _ytm_download(url, only=todo, folder=folder, total=len(todo))
                f = f or (folder if _songs(folder) else None)
            else:
                f = folder
            if f:
                return process_folder(f, len(set(todo)) - (_songs(f) - had))
        f = _ytm_download(url)
        if f is None:
            report(0.0, "Couldn't download that playlist - is the YouTube Music link right (and public)?", "error")
            return 1
        return process_folder(f)
    os.makedirs(DATA, exist_ok=True)
    s = _sync(url, youtube=False)
    if s is not None:
        folder, todo, name, total = s
        if not todo:
            return process_folder(folder)
        url_args = todo if len(todo) <= 400 else [url]    # only the missing tracks go to spotDL (Windows
                                                          # command lines cap ~32k chars: huge lists fall back)
    else:
        url_args = [url]
    report(0.03, "Warming up spotDL")
    before = {d: os.path.getmtime(os.path.join(DATA, d)) for d in os.listdir(DATA)}
    # one pass: spotDL names the folder after the playlist ({list-name}) and skips songs already there,
    # so re-adding a playlist only fetches what's new. ("spotdl save" first took 3.5 min for 50 songs.)
    out_t = os.path.join(folder, "{artists} - {title}.{output-ext}") if s is not None else \
        os.path.join(DATA, "{list-name}", "{artists} - {title}.{output-ext}")
    proc = subprocess.Popen([sys.executable, "-m", "spotdl", "download", *url_args, "--output", out_t],
                            cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", creationflags=NOWIN,
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    info = {"name": s[2] if s else "", "total": len(url_args) if s else 0, "phase": "Warming up spotDL", "last": "",
            "failed": 0}

    def read():
        for line in proc.stdout:
            line = line.strip()
            m = re.search(r"Found (\d+) songs in (.+?) \((?:Playlist|Album)\)", line)
            if m:
                info["total"], info["name"] = int(m.group(1)), m.group(2).strip()
                info["phase"] = f"matching {info['total']} songs on YouTube"
            elif line.startswith("Processing query"):
                info["phase"] = "finding the songs on Spotify"
            elif line.startswith("Downloaded"):
                m = re.match(r'Downloaded "(.+?)"', line)
                info["last"] = m.group(1) if m else ""
            elif line.startswith("Skipping"):
                info["last"] = "already have " + line[9:].split(" (")[0]
            elif "No results found" in line or "LookupError" in line or "AudioProviderError" in line:
                info["failed"] += 1
    threading.Thread(target=read, daemon=True).start()

    def folder():
        if s is not None:
            return s[0]
        if info["name"] and os.path.isdir(os.path.join(DATA, _safe(info["name"]))):
            return os.path.join(DATA, _safe(info["name"]))      # re-added playlist: its folder already exists
        dirs = [d for d in os.listdir(DATA) if os.path.isdir(os.path.join(DATA, d))]
        new = [d for d in dirs if d not in before or os.path.getmtime(os.path.join(DATA, d)) > before[d]]
        return os.path.join(DATA, max(new, key=lambda d: os.path.getmtime(os.path.join(DATA, d)))) if new else None

    base = _songs(s[0]) if s is not None else 0          # songs it already had: the bar counts new ones
    while proc.poll() is None:
        f = folder()
        n = max(0, (_songs(f) if f else 0) - base)
        name, total = info["name"] or "playlist", info["total"]
        if n == 0 and not info["last"]:
            text = f"{name}: {info['phase']}" if info["name"] else info["phase"]
        else:
            text = f"{name}: downloading {n}/{total or '?'}" + (f" - {info['last'][:60]}" if info["last"] else "")
            if info["failed"]:
                text += f" ({info['failed']} not found)"
        stage("download", n, total or 1, text, name)
        time.sleep(2)
    if s is not None:                                    # what spotDL missed (Spotify refuses after many lookups)
        from . import playlist_sync as PS
        try:
            PS.fill(_sync.tracks, s[0], lambda k, n, t: stage("download", k, n, f"{s[2]}: finding what's missing {k + 1}/{n} - {t[:60]}", s[2]))
        except Exception as e:
            print("fill:", repr(e)[:200], flush=True)
    f = folder()
    if f is None and info["name"]:                       # nothing new: everything was already downloaded
        f = os.path.join(DATA, _safe(info["name"]))
    if not f or not os.path.isdir(f) or _songs(f) == 0:
        report(0.0, "Couldn't download that playlist - is the Spotify link right (and public)?", "error")
        return 1
    # 2. the usual ingest, with progress
    return process_folder(f, len(set(todo)) - (_songs(f) - base) if s is not None else info["failed"])


def _job_alive(path: str) -> bool:
    """Does the process that wrote this pid file still run? A file left behind by a killed one is removed."""
    try:
        pid = int(open(path, encoding="utf-8").read().strip() or 0)
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        return True
    try:
        import psutil
        alive = psutil.pid_exists(pid) and any("conductor" in a for a in psutil.Process(pid).cmdline())
    except ImportError:
        return True
    except Exception:                                       # gone meanwhile, or not ours to look at
        alive = False
    if not alive:
        try:
            os.remove(path)
        except OSError:
            pass
    return alive


def start(url: str) -> bool:
    """From the app: run it in its own process (heavy; keeps the music smooth). One job at a time, from the first
    second: 2026-12-12 a second Enter during the download started a twin that then reported its playlist "ready"."""
    lock = os.path.join(HERE, "cache", "ingest.lock")
    job = os.path.join(HERE, "cache", "addlist.pid")
    if _redo["job"] and not url.startswith("redo:") and _stop_redo():      # a new playlist goes first; the redo carries on after it
        _redo.update(job=None, tried=False)
    if _job_alive(lock) or (os.path.exists(job) and _job_alive(job)):
        return False                                        # the caller says so; the running job's progress stays
    if not url.startswith("redo:"):                         # (a redo speaks up once it has found songs to do)
        report(0.0, "Starting")
    log = open(os.path.join(HERE, "cache", "addlist.log"), "a", encoding="utf-8")
    # python.exe (not the app's pythonw): a console process with CREATE_NO_WINDOW gets a hidden console that
    # spotDL's ffmpeg children share; under pythonw every ffmpeg opened its own window and tabbed you out
    exe = sys.executable.replace("pythonw.exe", "python.exe").replace("pythonw3", "python3")
    p = subprocess.Popen([exe, "-m", "conductor.addlist", url], cwd=HERE, stdout=log, stderr=log,
                         creationflags=NOWIN, env={**os.environ, "PYTHONIOENCODING": "utf-8", "CONDUCTOR_APP_PID": str(os.getpid())})
    try:
        with open(job, "w", encoding="utf-8") as f:
            f.write(str(p.pid))
    except OSError:
        pass
    return True


_redo = {"t": -1e9, "job": None, "tried": False, "busy": False, "n": None}


def _stop_redo() -> bool:
    """End a running redo (it would keep its graphics memory while suspended). Only that job, never a playlist import."""
    try:
        import psutil
    except ImportError:
        return False
    hit = []
    for p in psutil.process_iter(["cmdline"]):
        try:
            a = p.info["cmdline"] or []
            if "conductor.addlist" in a and a[-1].startswith("redo:"):
                hit += p.children(recursive=True) + [p]
        except (psutil.Error, OSError):
            pass
    for p in hit:
        try:
            p.kill()
        except (psutil.Error, OSError):
            pass
    if hit:
        report(1.0, "Splitting songs again: stopped for now", "done")
    return bool(hit)


def redo_tick(on: bool, in_mission: bool, playlist: str, now: float) -> None:
    """From the app loop: the mod's "Redo older songs" option. Starts the redo outside missions when songs are left, stops
    it for a mission or when the option goes off. One that ended on its own isn't started again until the option is
    switched off and on, or the next game start."""
    r = _redo
    if not on:
        r.update(tried=False, n=None)
        if r["job"]:
            _stop_redo()
            r["job"] = None
        return
    if in_mission:
        if r["job"]:
            if _stop_redo():
                r["tried"] = False
            r["job"] = None
        return
    if now - r["t"] < 5.0:
        return
    r["t"] = now
    if r["job"] or r["tried"] or r["busy"]:
        if r["job"] and not _job_alive(os.path.join(HERE, "cache", "addlist.pid")):
            r["job"] = None                                 # ended on its own
        return
    if r["n"] is None:                                      # count off the main loop: it reads every playlist folder
        r["busy"] = True

        def count():
            try:
                from . import splitter
                from .playlists import all_playlists
                r["n"] = len(splitter.pending(all_playlists().values()))
            except Exception as e:
                print("songs to split again:", repr(e)[:200], flush=True)
                r["n"] = 0
            finally:
                r["busy"] = False
        threading.Thread(target=count, daemon=True).start()
        return
    if r["n"] == 0:
        r["tried"] = True
    elif start("redo:" + playlist):                         # (False: a playlist is being added - after it)
        r.update(job=True, tried=True, n=None)


_hold = {"t": 0.0, "pids": set(), "on": False}


def hold(in_mission: bool, now: float) -> None:
    """User 2026-12-05: no background jobs while playing (a playlist ingest cost ~10 fps mid-mission).
    From the app loop: suspend every running ingest (and its workers / downloads) while in a mission,
    resume once out. Finds them by command line, so it also catches one started before an app restart.
    Windows suspends stack, so each pid is suspended once and resumed once (tracked in pids)."""
    if now - _hold["t"] < (10.0 if in_mission and _hold["pids"] else 2.0):
        return
    _hold["t"] = now
    if not in_mission and not _hold["pids"]:
        return
    try:
        import psutil
    except ImportError:
        return
    if not in_mission:
        for pid in _hold["pids"]:
            try:
                psutil.Process(pid).resume()
            except (psutil.Error, OSError):
                pass
        _hold["pids"] = set()
        print("♪ playlist processing resumed", flush=True)
        return
    procs = []
    for p in psutil.process_iter(["cmdline"]):
        try:
            if "conductor.addlist" in (p.info["cmdline"] or []):
                procs += [p] + p.children(recursive=True)
        except (psutil.Error, OSError):
            pass
    new = [p for p in procs if p.pid not in _hold["pids"]]
    for p in new:
        try:
            p.suspend()
            _hold["pids"].add(p.pid)
        except (psutil.Error, OSError):
            pass
    if new:
        print(f"♪ playlist processing paused for the mission ({len(new)} processes)", flush=True)


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1]))
    except Exception as e:              # else the bar stands at its last step for ever
        import traceback
        traceback.print_exc()
        report(0.0, f"Adding the playlist stopped with an error ({type(e).__name__}) - see cache/addlist.log", "error")
        raise SystemExit(1)
