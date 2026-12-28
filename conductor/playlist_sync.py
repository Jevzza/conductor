"""Add a playlist by fetching only what you don't already have (2026-12-09).

Before downloading, the playlist's track list is read (Spotify: metadata only, a few seconds; YouTube: flat list).
Each track is matched against every song already on disk, in any playlist folder:

  in this playlist's folder already   -> nothing to do
  in another playlist's folder        -> linked, not copied: listed in <folder>/.conductor_links.json, which
                                         library.scan() reads. Same file path = same analysis/stems caches, so it
                                         is neither downloaded nor processed again.
  nowhere                             -> downloaded (only these URLs are handed to spotDL / yt-dlp)

Matching is by first artist + title, normalised (case, accents, punctuation, "feat." parts ignored).
"""
from __future__ import annotations

import json
import os
import re
import unicodedata

LINKS = ".conductor_links.json"
AUDIO = (".mp3", ".m4a", ".flac", ".ogg", ".opus", ".wav")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().casefold()
    s = re.sub(r"[\(\[]\s*(feat|ft|with)\.?\s[^\)\]]*[\)\]]", " ", s)       # "(feat. X)" is not part of the title
    s = re.sub(r"\s(feat|ft)\.?\s.*$", " ", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def key(artists, title: str) -> str:
    first = artists[0] if isinstance(artists, (list, tuple)) and artists else (artists or "")
    first = str(first).split(",")[0]
    return norm(first) + "|" + norm(title)


def file_key(path: str) -> str | None:
    """'Artist A, Artist B - Title.mp3' (how spotDL / yt-dlp name downloads) -> match key."""
    stem = os.path.splitext(os.path.basename(path))[0]
    if " - " not in stem:
        return None
    artists, title = stem.split(" - ", 1)
    return key(artists, title)


def read_links(folder: str) -> list[str]:
    p = os.path.join(folder, LINKS)
    try:
        return [x for x in json.load(open(p, encoding="utf-8")) if isinstance(x, str)]
    except (OSError, ValueError):
        return []


def write_links(folder: str, paths: list[str]) -> None:
    p = os.path.join(folder, LINKS)
    keep = sorted({os.path.abspath(x) for x in read_links(folder) + paths if os.path.exists(x)})
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(keep, f, indent=1, ensure_ascii=False)
    os.replace(tmp, p)


def local_index(skip_folder: str | None = None) -> dict[str, str]:
    """match key -> a real file already on disk, across every playlist folder (not via links)."""
    from .playlists import all_playlists, DATA
    folders = set(os.path.normcase(os.path.normpath(f)) for f in all_playlists().values())
    if os.path.isdir(DATA):
        folders |= {os.path.normcase(os.path.normpath(os.path.join(DATA, d))) for d in os.listdir(DATA)
                    if os.path.isdir(os.path.join(DATA, d))}
    skip = os.path.normcase(os.path.normpath(skip_folder)) if skip_folder else None
    idx = {}
    for f in sorted(folders):
        if f == skip or not os.path.isdir(f):
            continue
        for root, _d, files in os.walk(f):
            for n in files:
                if n.lower().endswith(AUDIO):
                    k = file_key(n)
                    if k and k not in idx:
                        idx[k] = os.path.join(root, n)
    return idx


def spotify_tracks(url: str):
    """(playlist name, [(artists, title, track url)]) from Spotify metadata only - no YouTube matching."""
    from spotdl.utils.spotify import SpotifyClient
    from spotdl.utils.config import DEFAULT_CONFIG
    try:
        SpotifyClient.init(DEFAULT_CONFIG["client_id"], DEFAULT_CONFIG["client_secret"])
    except Exception:
        pass                                              # already initialised in this process
    if "/album/" in url:
        from spotdl.types.album import Album as L
    else:
        from spotdl.types.playlist import Playlist as L
    meta, songs = L.get_metadata(url)
    return meta.get("name") or "", [(list(s.artists), s.name, s.url) for s in songs]


def youtube_tracks(url: str):
    """(playlist title, [(artists, title, video url)]) from yt-dlp's flat listing."""
    import yt_dlp
    with yt_dlp.YoutubeDL({"quiet": True, "extract_flat": "in_playlist", "skip_download": True}) as y:
        info = y.extract_info(url, download=False)
    out = []
    for e in info.get("entries") or []:
        if not e:
            continue
        artist = e.get("artist") or (e.get("artists") or [None])[0] or (e.get("uploader") or e.get("channel") or "")
        artist = re.sub(r"\s*-\s*Topic$", "", artist or "")
        out.append(([artist], e.get("track") or e.get("title") or "", e.get("url") or e.get("webpage_url")))
    return (info.get("title") or "").replace("Album - ", ""), out


def find_ytm(artists, title: str, yt=None) -> str | None:
    """The song's video id on YouTube Music without asking Spotify; only when title and one artist are the same."""
    if yt is None:
        from ytmusicapi import YTMusic
        yt = YTMusic()
    want, who = set(norm(title).split()), {norm(a) for a in artists} - {""}
    if not want or not who:                                   # (a title in another script leaves nothing to compare)
        return None
    for r in yt.search(f"{', '.join(artists)} - {title}", filter="songs", limit=5) or []:
        them = {norm(a.get("name") or "") for a in r.get("artists") or []}
        if r.get("videoId") and set(norm(r.get("title") or "").split()) == want and who & them:
            return r["videoId"]
    return None


def fill(tracks, folder: str, progress=None) -> int:
    """Fetch the tracks still missing from the folder straight from YouTube Music. 2026-12-26: Spotify refuses song lookups
    after a burst of them, spotDL then gives up, and 37 of 40 songs came out as "not found". Returns how many it got."""
    import yt_dlp
    from ytmusicapi import YTMusic
    todo, seen = [], set()
    urls = set(plan(tracks, folder)["download"])
    for a, t, u in tracks:
        if u in urls and key(a, t) not in seen:
            seen.add(key(a, t))
            todo.append((a, t))
    yt, got = YTMusic() if todo else None, 0
    for i, (a, t) in enumerate(todo):
        if progress:
            progress(i, len(todo), f"{a[0] if a else ''} - {t}")
        try:
            vid = find_ytm(a, t, yt)
            if vid is None:
                print("not on YouTube Music:", ", ".join(a), "-", t, flush=True)
                continue
            name = re.sub(r'[<>:"/\\|?*]', "", f"{', '.join(a)} - {t}").strip(" .")[:180]
            opts = {"format": "bestaudio/best", "quiet": True, "no_warnings": True, "noprogress": True,
                    "outtmpl": os.path.join(folder, name.replace("%", "%%") + ".%(ext)s"),
                    "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "mp3", "preferredquality": "0"},
                                       {"key": "FFmpegMetadata"}]}
            with yt_dlp.YoutubeDL(opts) as y:
                y.download([f"https://music.youtube.com/watch?v={vid}"])
            got += os.path.exists(os.path.join(folder, name + ".mp3"))
        except Exception as e:                                # one song must not stop the others
            print("could not fetch", t, repr(e)[:160], flush=True)
    return got


def plan(tracks, folder: str) -> dict:
    """Split a track list into have-here / link-from-elsewhere / download."""
    here = {}
    if os.path.isdir(folder):
        for n in os.listdir(folder):
            if n.lower().endswith(AUDIO):
                k = file_key(n)
                if k:
                    here[k] = os.path.join(folder, n)
    for p in read_links(folder):
        k = file_key(p)
        if k and os.path.exists(p):
            here.setdefault(k, p)
    idx = local_index(skip_folder=folder)
    have, link, get = [], [], []
    for artists, title, url in tracks:
        k = key(artists, title)
        if k in here:
            have.append((artists, title))
        elif k in idx:
            link.append(idx[k])
        else:
            get.append(url)
    return {"have": have, "link": link, "download": get}
