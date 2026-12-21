"""Conductor CLI.

  python -m conductor analyze  --music <music folder>
  python -m conductor run      --music <music folder> --profile profiles/darktide.json [--player local|spotify|none]
  python -m conductor spotify-link --music ... --client-id XXXX
  python -m conductor watch    [--events path]      # just print what the bridge sends
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

from .events import DEFAULT_EVENT_PATH, FileTail
from .library import Library

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CACHE = os.path.join(HERE, "cache")
DEFAULT_PROFILE = os.path.join(HERE, "profiles", "darktide.json")

def _library(args) -> Library:
    lib = Library.build(args.music, args.cache, progress=lambda m: print(m, file=sys.stderr))
    links = os.path.join(args.cache, "spotify_map.json")
    if os.path.exists(links):
        with open(links, encoding="utf-8") as f:
            m = json.load(f)
        for t in lib.tracks:
            t.spotify_uri = m.get(t.path)
    if not lib.tracks:
        sys.exit(f"No playable audio found in {args.music}")
    return lib


def cmd_analyze(args):
    lib = _library(args)
    print(lib.summary())


def cmd_watch(args):
    tail = FileTail(args.events)
    print(f"watching {args.events}")
    while True:
        for ev in tail.poll():
            print(ev.kind, ev.data)
        time.sleep(0.1)


def cmd_run(args):
    from .app import run
    run(args)


def cmd_downvotes(args):
    from .downvotes import DEFAULT_PATH, Downvotes
    dv = Downvotes(DEFAULT_PATH)
    if args.remove:
        gone = dv.remove_matching(args.remove)
        dv.write_mirror()
        for e in gone:
            print(f"back in {e['playlist']}: {e['title']}")
        if not gone:
            print(f"no downvoted song matches '{args.remove}'")
        return
    rows = dv.rows()
    if not rows:
        print("no downvoted songs")
    for _, pl, title in rows:
        print(f"{pl}: {title}")


def _norm(s: str) -> str:
    s = re.sub(r"\(.*?\)|\[.*?\]|feat\..*", "", s.lower())
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def cmd_spotify_link(args):
    """Match each local file to a Spotify track URI by searching 'artist - title' from the filename."""
    import spotipy
    from spotipy.oauth2 import SpotifyPKCE
    sp = spotipy.Spotify(auth_manager=SpotifyPKCE(
        client_id=args.client_id or os.environ["SPOTIFY_CLIENT_ID"],
        redirect_uri="http://127.0.0.1:8765/callback",
        scope="user-read-playback-state", cache_path=os.path.join(args.cache, ".spotify_token")))
    from .library import scan
    out_path = os.path.join(args.cache, "spotify_map.json")
    mapping = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
    for path in scan(args.music):
        if path in mapping:
            continue
        name = os.path.splitext(os.path.basename(path))[0]
        res = sp.search(q=name.replace(" - ", " "), type="track", limit=5)["tracks"]["items"]
        want = _norm(name)
        best = next((r for r in res if _norm(r["name"]) in want), res[0] if res else None)
        if best:
            mapping[os.path.abspath(path)] = best["uri"]
            print(f"✓ {name}  →  {best['artists'][0]['name']} - {best['name']}")
        else:
            print(f"✗ {name}")
    os.makedirs(args.cache, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=1)
    print(f"saved {out_path} — edit it to fix any wrong matches")


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass
    p = argparse.ArgumentParser(prog="conductor")
    p.add_argument("--cache", default=DEFAULT_CACHE)
    sub = p.add_subparsers(dest="cmd", required=True)

    def music(sp):
        sp.add_argument("--music", required=True, help="folder of your audio files")

    a = sub.add_parser("analyze"); music(a); a.set_defaults(fn=cmd_analyze)
    w = sub.add_parser("watch"); w.add_argument("--events", default=DEFAULT_EVENT_PATH); w.set_defaults(fn=cmd_watch)
    r = sub.add_parser("run", help="play along with the game (settings from config.json)")
    r.add_argument("--music", help="folder of your audio files (default: config.json)")
    r.add_argument("--profile")
    r.add_argument("--events", default=DEFAULT_EVENT_PATH)
    r.add_argument("--player", choices=["local", "spotify", "none"])
    r.add_argument("--volume", type=float)
    r.add_argument("--client-id")
    r.add_argument("--background", action="store_true",
                   help="started by the game mod: log to cache/conductor.log, exit when the game closes")
    r.set_defaults(fn=cmd_run)
    rt = sub.add_parser("downvotes", help="list the downvoted songs per playlist, or --remove <title text> to bring songs back")
    rt.add_argument("--remove", metavar="TEXT"); rt.set_defaults(fn=cmd_downvotes)
    ig = sub.add_parser("ingest", help="download (optional) and fully analyse a playlist folder")
    ig.add_argument("--music", required=True, help="playlist folder (created if missing)")
    ig.add_argument("--spotify", help="Spotify playlist URL to download into the folder with spotDL")
    ig.add_argument("--name", help="playlist name shown in game (default: folder name)")
    ig.set_defaults(fn=lambda a: __import__("conductor.ingest", fromlist=["ingest"]).ingest(
        a.music, spotify=a.spotify, name=a.name))
    sa = sub.add_parser("standalone", help="no game: a web page with Calm/Tension/Fight/Horde/Boss + Pause buttons")
    sa.add_argument("--playlist"); sa.add_argument("--port", type=int, default=8770); sa.add_argument("--lan", action="store_true")
    sa.add_argument("--no-browser", action="store_true", help="don't open the page in the browser")
    sa.set_defaults(fn=lambda a: __import__("conductor.standalone", fromlist=["main"]).main(
        a.playlist, a.port, a.lan, browser=not a.no_browser))
    sl = sub.add_parser("spotify-link"); music(sl); sl.add_argument("--client-id"); sl.set_defaults(fn=cmd_spotify_link)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
