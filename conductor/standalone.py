"""Standalone mode (user 2026-11-26: "used for a D&D tabletop session"): no game, no telemetry. A local
web page with one button per music state - Calm, Tension, Fight, Horde, Boss - and Pause, which fades
the music out (Play fades it back in where it was). The Conductor net picks the music as in game, from
made-up telemetry per button (standalone_net.py), and the part it picks loops until the next press. Without a
graphics card that can run the net, standalone mode stays off (as the game does).

    python -m conductor standalone [--playlist NAME] [--port 8770] [--lan] [--no-browser]

Open http://127.0.0.1:8770 (with --lan, any device on your network can open it, e.g. a phone/tablet
at the table).
"""
from __future__ import annotations

import ipaddress
import json
import os
import re
import socket
import socketserver
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from .profile import Intent
from .standalone_page import PAGE

STATES = ("calm", "build", "fight", "horde", "boss")
LABEL = {"calm": "Calm", "build": "Tension", "fight": "Fight", "horde": "Horde", "boss": "Boss"}
# what the director reads for each state (state_of: mode/tier; tension via forced_state)
INTENT = {
    "calm": dict(energy=0.2, tension=0.0, mode="explore", tier=0),
    "build": dict(energy=0.45, tension=0.8, mode="explore", tier=0, building=True),
    "fight": dict(energy=0.7, tension=0.5, mode="combat", tier=1),
    "horde": dict(energy=0.85, tension=0.6, mode="combat", tier=2),
    "boss": dict(energy=1.0, tension=0.7, mode="combat", tier=3),
}
FADE_OUT, FADE_IN = 3.0, 2.0


def _style_name(style: str) -> str:
    import re
    m = re.match(r"(basscarry|rhyfirst|drumbridge|melfirst|hookover|breakdown)(\d+)", style)
    if m:
        nm = {"basscarry": "Bass carry", "rhyfirst": "Rhythm first", "drumbridge": "Drum bridge",
              "melfirst": "Melody first", "hookover": "Hook over", "breakdown": "Breakdown"}[m.group(1)]
        return f"Layered: {nm} ({m.group(2)} bars)"
    from .song_roles import UNLOCKED
    if style == UNLOCKED:
        return "Layered: fallback AI blend (4 bars, fixed: beats not steady)"
    m = re.match(r"gen(\d+)_", style)
    if m:
        return f"Layered: AI blend ({m.group(1)} bars)"
    m = re.match(r"xfade(\d)", style)
    if m:
        return f"{m.group(1)}-bar crossfade"
    return {"punch": "Punch in (on the beat)", "blend": "Quick blend", "game": "Darktide-style change",
            "mix": "DJ mix", "dj": "DJ mix", "djverb": "DJ mix + reverb tail", "djblend": "DJ blend",
            "seam": "Seamless jump", "echo": "Echo out", "plain": "Cut", "strip2": "Riser build (2 bars)",
            "strip4": "Riser build (4 bars)", "fill1": "Drum fill in"}.get(style, style)


def _intent(st: str) -> Intent:
    return Intent(scene="mission", urgent=st == "boss", dynamic=True, family="mission", **INTENT[st])


class Session:
    def __init__(self, playlist: str | None, cache: str):
        from . import playlists as pls
        from .library import Library
        from .players import LocalPlayer
        from .downvotes import DEFAULT_PATH, Downvotes
        self.cache = cache
        self.ratings = Downvotes(DEFAULT_PATH, mirror=None)     # the game's downvoted songs, read-only here (kept name: `ratings=` of the directors)
        from .app import saved_volume
        self.player = LocalPlayer(volume=saved_volume("standalone"))     # the level it was left at; quiet the first time
        self.lists, self.ready = {}, {}
        self.playlist, self.lib, self.director = None, None, None
        self.job = None                       # a playlist being added / processed: {"frac", "text", "state", "name"}
        self._job_seen = None
        self._net_tried = set()               # playlists already sent through once for the net's own data
        self._refresh_lists()
        try:
            cfg_cur = json.load(open(pls.CONFIG_PATH, encoding="utf-8")).get("playlist") if os.path.exists(pls.CONFIG_PATH) else None
        except ValueError:
            cfg_cur = None
        done = [n for n in self.lists if self.ready.get(n, (0, 0))[0] > 0]
        pick = next((n for n in (playlist, cfg_cur) if n in done), done[0] if done else None)
        self.state = "calm"
        self.paused = True                    # nothing plays until the DM presses a state (or Play)
        self.started = False
        self.lock = threading.Lock()          # held through a decision, up to a few seconds: never by a button
        self._gate = threading.Lock()         # paused or not + starting / stopping the sound + playing a cue: held briefly
        self._pauses = 0                      # which pause this is: an old one's timer must not stop the sound
        self._next = False                    # "next song" pressed, for the director's next tick
        self._held = None                     # (cue, state, playlist) decided just before a pause
        self.closed = False
        self.msg = "Add a playlist below to start (a Spotify or YouTube Music link)" if not self.lists else \
            "Pick a playlist below - it gets processed first" if pick is None else ""
        if pick:
            self._open(pick)
        self.change = None                    # the last change requested: what it'll look like (the page draws it)
        self._idle = 0.0                      # s the music stood still: the net's clock stands still with it

    # ── buttons ──
    def set_state(self, st: str) -> None:
        if self.director is None:
            self.msg = "No songs ready yet - add or pick a playlist below"
            return
        # 2026-11-28: no lock here - a decision in progress holds it for up to a few seconds, and a press must
        # land at once (plain assignments; the director picks the new state up on its next tick)
        if True:
            self.press_t = time.monotonic()                 # the display's lead-in starts at the press
            if st != self.state:
                self.pressed_from = self.state if self.started else None
            self.state = st
            self.director.forced_state = st
            self._resume()
            self.msg = LABEL[st]

    def pause(self) -> None:
        with self._gate:
            if self.paused or not self.started:
                return
            self.paused = True
            self._pauses += 1
            mine = self._pauses
            self.player.set_trim(0.0, FADE_OUT)
            def stop():
                time.sleep(FADE_OUT + 0.3)
                with self._gate:
                    if self.paused and self._pauses == mine:
                        try:
                            self.player._stream.stop()     # freezes the song where it is
                        except Exception:
                            pass
            threading.Thread(target=stop, daemon=True).start()
            self.msg = "Paused"

    def _resume(self) -> bool:
        with self._gate:
            if not self.paused:
                return False
            self.paused = False
            try:
                if not self.player._stream.active:
                    self.player._stream.start()
            except Exception:
                pass
            self.player.set_trim(1.0, FADE_IN)
            return True

    def play(self) -> None:
        if self.director is None:
            self.msg = "No songs ready yet - add or pick a playlist below"
            return
        if self._resume():
            self.msg = LABEL[self.state]

    def next_song(self) -> None:
        if self.director is None:
            return
        self._next = True
        self.msg = "Next song"

    def set_volume(self, v: float) -> None:
        self.player.volume = max(0.0, min(1.0, v))
        from .app import save_volume
        save_volume("standalone", self.player.volume)

    def _refresh_lists(self) -> None:
        from . import playlists as pls
        try:
            pls.write_index()                 # also finds folders pasted into data/playlists
        except Exception as e:
            print("playlists:", e, flush=True)
        self.lists = pls.all_playlists()
        rd = {}
        for n, f in self.lists.items():
            try:
                rd[n] = pls.counts(f)
            except Exception:
                rd[n] = (0, 0)
        self.ready = rd

    def _open(self, name: str) -> bool:
        """Play from this playlist; one that isn't processed yet gets processed first (then opens by itself)."""
        from .library import Library
        ready, total = self.ready.get(name, (0, 0))
        if ready < total:
            self._process(name)
        if ready == 0:
            return False
        lib = Library.build(self.lists[name], self.cache, progress=lambda m: None, backfill=False, cached_only=True)
        if not lib.tracks:
            return False
        new = None
        if self.director is None:
            from . import standalone_net
            new = standalone_net.make(lib, self.ratings, self.player)
            if new is None:                     # 2026-12-20: the net is the only player; without it, standalone stays off
                from .app import NEEDS
                self.msg = f"Standalone mode needs the Conductor net and {NEEDS}: {standalone_net.WHY}"
                print(self.msg, flush=True)
                return False
        with self.lock:
            self.playlist, self.lib = name, lib
            self.ratings.use(name)
            if self.director is None:
                new.forced_state = self.state
                self.director = new
                def _warm():                    # 2026-11-28: the first change ran 6 s late loading these
                    try:
                        from . import policy as _pol
                        _pol.current()
                    except Exception as e:
                        print('warm-up skipped:', e, flush=True)
                import threading as _th
                _th.Thread(target=_warm, daemon=True).start()
            else:
                self.director.lib = lib
                if self.started:
                    self.director.skip()
            if not (self.job and self.job.get("state") == "running"):
                self.msg = f"{name}: {len(lib.tracks)} songs ready"
        if ready >= total:
            self._for_net(name)
        return True

    def _for_net(self, name: str) -> None:
        """A playlist processed before there was a net: get its songs ready for it, once, while they already play."""
        if not hasattr(self.director, "give_up") or name in self._net_tried:
            return
        from . import addlist
        from .app import net_lacks
        self._net_tried.add(name)
        try:
            if net_lacks(self.lists[name]) and addlist.start("local:" + self.lists[name]):
                self._want = name
                self.msg = f"{name}: ready to play - also getting its songs ready for the neural net"
        except Exception as e:
            print("songs for the net:", e, flush=True)

    def _process(self, name: str) -> None:
        from . import addlist
        ready, total = self.ready.get(name, (0, 0))
        if addlist.start("local:" + self.lists[name]):
            self.msg = f"Processing {name}: {total - ready} songs (a few minutes each on a GPU)"
            self._want = name
        else:
            self.msg = "Already processing a playlist - pick it again when that's done"

    def set_playlist(self, name: str) -> None:
        if name not in self.lists or name == self.playlist:
            return
        if not self._open(name):
            self.msg = self.msg if self.msg.startswith(("Processing", "Already", "Standalone mode needs")) else f"{name} has no songs yet"

    def add(self, url: str) -> None:
        from . import addlist
        url = url.strip()
        if not url.startswith("http"):
            self.msg = "Paste a Spotify or YouTube Music playlist link"
            return
        if addlist.start(url):
            self.msg = "Adding playlist - downloading, then processing (progress below)"
            self._want = "*"
        else:
            self.msg = "Already adding a playlist - wait for it to finish"

    def _poll_job(self) -> None:
        """The add/process job's progress (the same file the game's on-screen bar reads)."""
        from . import addlist
        try:
            with open(addlist.PROGRESS, encoding="utf-8") as f:
                frac, text, state, name = (f.readline().rstrip("\n").split("|") + ["", "", "", ""])[:4]
            st = os.path.getmtime(addlist.PROGRESS)
        except (OSError, ValueError):
            return
        if not getattr(self, "_want", None) and state != "running":
            self.job = None                   # nothing of ours (an old finished job, or none)
            return
        try:
            self.job = {"frac": float(frac), "text": text, "state": state, "name": name}
        except ValueError:
            return
        if state in ("done", "error") and self._job_seen != st:
            self._job_seen = st
            if getattr(self, "_want", None):
                self._refresh_lists()
                want, self._want = self._want, None
                if state == "done" and (self.lib is None or want == "*" or want == name) and name in self.lists:
                    self._open(name)
                self.msg = text

    def _note_cue(self, cue, prev_state, pos) -> None:
        """What the page shows: from -> to, the kind of change, when it starts, how long, and each layer's
        level across it (the real lanes once the player has built the blend)."""
        from . import routes
        r = cue.route or {}
        style = r.get("style") or cue.style or "punch"
        old = self.player.now_playing() or self.director.track
        now = time.monotonic()
        starts_in = max(0.0, (cue.at - pos) if (cue.at is not None and pos is not None) else (cue.delay or 0.0))
        # 2026-11-28: position() counts samples handed to the
        # sound card; you hear them one output buffer later (~0.19 s here), so the playhead waits for that too
        lat = float(getattr(getattr(self.player, "_stream", None), "latency", 0.0) or 0.0)
        layered = bool(r.get("layered")) or style in routes.LAYER_STYLES
        if layered:
            length = routes._bars_len(cue.track, float(cue.start), routes.LEAD_STYLES.get(style, 4))
            try:
                lanes = routes.layer_plan(style, routes.lands_on_drop(cue.track, float(r.get("land", cue.start))))
            except Exception:
                lanes = []
        else:
            length = float(r.get("dur") or cue.fade or 0.5)
            if style == "punch" or length < 0.6:
                lanes = [{"lane": "Old song", "pts": [(0, 1), (0.98, 1), (1, 0)]},
                         {"lane": "New song", "pts": [(0, 0), (0.98, 0), (1, 1)]}]
            else:
                lanes = [{"lane": "Old song", "pts": [(0, 1), (1, 0)]}, {"lane": "New song", "pts": [(0, 0), (1, 1)]}]
        same = old is not None and old.path == cue.track.path
        self.press_t = getattr(self, "press_t", -1e9)
        frm = getattr(self, "pressed_from", prev_state)
        self.pressed_from = self.state                     # later changes within the same state: X -> X
        self.change = {"id": int(now * 1000), "from_state": frm, "to_state": self.state,
                       "from": old.title if old else "", "to": cue.track.title, "same_song": same,
                       "style": style, "kind": _style_name(style), "layered": layered,
                       "t0": now + starts_in + lat, "length": round(float(length), 2), "lanes": lanes,
                       "lead": round(now + starts_in - self.press_t if now - getattr(self, "press_t", -1e9) < 30
                                     else starts_in, 2),
                       "plan_from": id(routes.LAST_PLAN), "actual": False}

    def status(self) -> dict:
        from . import routes
        t = self.player.now_playing() or (self.director.track if self.director else None)
        ch = None
        if self.change:
            c = self.change
            if c["layered"] and not c["actual"] and routes.LAST_PLAN and id(routes.LAST_PLAN) != c["plan_from"]:
                c["lanes"], c["actual"] = routes.LAST_PLAN, True        # the blend as the player really built it
                c["length"] = round(c["length"] + getattr(routes, "LAST_SHIFT", 0) / routes.SR, 2)   # tempo glide: real length
            now = time.monotonic()
            ch = {k: v for k, v in c.items() if k not in ("t0", "plan_from")}
            ch["starts_in"] = round(c["t0"] - now, 2)
        job = self.job if self.job and (self.job.get("state") == "running" or getattr(self, "_want", None)) else None
        msg = self.msg
        cpu = getattr(self.director, "cpu_why", None)     # 2026-12-20: the net on the processor, said as in the game chat
        if cpu:
            from .net_director import cpu_line
            msg = f"{msg} · {cpu_line(cpu)}" if msg else cpu_line(cpu)
        return {"state": self.state, "paused": self.paused, "song": t.title if t else "",
                "playlist": self.playlist, "msg": msg, "job": job,
                "playlists": [{"name": n, "ready": r, "total": tt} for n, (r, tt) in self.ready.items()],
                "volume": round(self.player.volume, 2), "change": ch,
                "engine": getattr(self.director, "engine", "director"), "say": getattr(self.director, "say", None)}

    # ── the director loop ──
    def _decide(self, now, pos):
        """One director tick. Anything that breaks: the net is out and restarted, as in the game."""
        d = self.director
        try:
            return d.tick(_intent(self.state), now - self._idle, pos)
        except Exception:
            print("Conductor net stopped, restarting:\n" + traceback.format_exc(limit=4), flush=True)
            d.give_up()
            return None

    def _stand_still(self, dt, moved) -> None:
        """While paused: the net's clock only runs as far as the song does, and after two minutes the GPU is freed."""
        self._idle += max(0.0, dt - (moved if 0 <= moved < dt + 0.5 else 0.0))
        self._still = getattr(self, "_still", 0.0) + dt
        if self._still >= 120.0 > self._still - dt and hasattr(self.director, "idle"):
            with self.lock:
                self.director.idle()

    def _play(self, cue, before, pos, st, lib) -> None:
        """A decided cue to the player - or kept for later when Pause was pressed while it was being decided."""
        if not self.paused:
            try:
                self._note_cue(cue, before, pos)
            except Exception as e:
                print("change display:", e, flush=True)
        with self._gate:
            if self.paused:
                self._held = (cue, before, st, lib)
                return
            self.player.play(cue)
            self.started = True

    def _after_pause(self, pos) -> bool:
        """The kept cue, once playing again: True = played. Dropped if another button was pressed since."""
        (cue, before, st, lib), self._held = self._held, None
        if st == self.state and lib is self.lib and not self._next:
            self._play(cue, before, pos, st, lib)
            return True
        self.director.forget()                                        # the director thinks that cue is playing
        return False

    def close(self) -> None:
        """The app is closing: no more decisions, the net off the GPU, the sound card released."""
        self.closed = True
        if self.lock.acquire(timeout=10.0):
            try:
                if hasattr(self.director, "idle"):
                    self.director.idle()
            finally:
                self.lock.release()
        self.player.close()

    def run(self) -> None:
        self._t_start = time.time()
        k, was, at = 0, time.monotonic(), None
        while not self.closed:
            now, here = time.monotonic(), self.player.position()
            if self.paused:
                self._stand_still(now - was, (here or 0.0) - (at or 0.0))
            else:
                self._still = 0.0
            was, at = now, here
            k += 1
            if k % 10 == 0:
                try:
                    self._poll_job()
                except Exception as e:
                    print("job poll:", e, flush=True)
            if self.director is not None and not self.paused and not (hasattr(self.player, "busy") and self.player.busy()):
                with self.lock:
                    if self.closed:
                        break
                    pos = self.player.position()
                    cue = None
                    if self._held is None or not self._after_pause(pos):
                        if self._next:
                            self._next = False
                            self.director.skip()
                        before, st = self.director.state, self.state
                        cue = self._decide(now, pos)
                if cue:
                    self._play(cue, before, pos, st, self.lib)
            time.sleep(0.1)


MAX_BODY = 64 * 1024
LAN_SUFFIXES = (".local", ".lan", ".home", ".internal", ".home.arpa", ".localdomain", ".fritz.box")


class _Reject(Exception):
    """A request we answer with an error: (HTTP status, what to tell the user)."""


def _host_ok(host: str) -> bool:
    """Is this Host header one of our own names (an IP address, localhost, this PC's name)? A public web address
    here means another site pointed its own name at us (DNS rebinding) to get around the Origin check."""
    try:
        name = (urlsplit("//" + host).hostname or "").rstrip(".")
    except ValueError:
        return False
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        pass
    return bool(name) and ("." not in name or name.endswith(LAN_SUFFIXES)
                           or name.split(".")[0] == socket.gethostname().split(".")[0].lower())


def _playlist_url(text: str) -> str | None:
    """The playlist link in what was pasted (phones share 'some text https://...'), or None."""
    m = re.match(r"\s*spotify:(playlist|album):(\w+)", text)
    if m:
        return f"https://open.spotify.com/{m.group(1)}/{m.group(2)}"
    m = re.search(r"https?://\S+", text)
    try:
        host = (urlsplit(m.group(0)).hostname or "") if m else ""
    except ValueError:
        host = ""
    return m.group(0) if re.search(r"(^|\.)(spotify\.com|youtube\.com|youtu\.be)$", host) else None


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 32
    # on Windows "reuse address" lets a second Conductor open the same port with no error at all, and the two
    # then get the browser's requests at random: ask for the port exclusively instead
    allow_reuse_address = os.name != "nt"

    def server_bind(self):
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        socketserver.TCPServer.server_bind(self)       # (HTTPServer's own looks the host name up: can take seconds)
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):    # a phone that went away is normal
            super().handle_error(request, client_address)


def make_server(app: dict, host: str, port: int) -> _Server:
    """The page and its buttons. app["sess"] is the Session, or None while it's still loading."""
    started = time.time()

    def status() -> dict:
        from . import addlist
        d = dict(app["sess"].status())
        try:                                            # the add job's last word, good or bad, until it's dismissed
            at = os.path.getmtime(addlist.PROGRESS)
            if d.get("job"):
                d["job"] = {**d["job"], "quiet_s": max(0, round(time.time() - at))}
            with open(addlist.PROGRESS, encoding="utf-8") as f:
                _, text, state, _ = (f.readline().rstrip("\n").split("|") + ["", "", "", ""])[:4]
            if state in ("done", "error") and at > started:
                d["result"] = {"id": int(at * 1000), "state": state, "text": text}
        except (OSError, ValueError):
            pass
        return d

    def act(path: str, d: dict) -> None:
        sess = app["sess"]
        if path == "/state":
            if d.get("state") not in STATES:
                raise _Reject(400, "state must be one of: " + ", ".join(STATES))
            sess.set_state(d["state"])
        elif path == "/pause":
            sess.pause()
        elif path == "/play":
            sess.play()
        elif path == "/next":
            sess.next_song()
        elif path == "/volume":
            v = d.get("volume")
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1:       # (NaN fails this too)
                raise _Reject(400, "volume must be a number from 0 to 1")
            sess.set_volume(float(v))
        elif path == "/playlist":
            name = d.get("name")
            if not isinstance(name, str) or name not in sess.lists:
                raise _Reject(400, "There is no playlist with that name")
            sess.set_playlist(name)
        elif path == "/add":
            url = _playlist_url(d["url"]) if isinstance(d.get("url"), str) else None
            if not url:
                raise _Reject(400, "That isn't a Spotify or YouTube Music playlist link")
            sess.add(url)
            if str(sess.msg).startswith("Already"):
                raise _Reject(409, sess.msg)

    POSTS = ("/state", "/pause", "/play", "/next", "/volume", "/playlist", "/add")

    class H(BaseHTTPRequestHandler):
        timeout = 15                                    # a client that promises a body and never sends it

        def log_message(self, *a):
            pass

        def _send(self, code: int, body: bytes, kind: str):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")     # no other site can put the buttons under its own
            self.end_headers()
            self.wfile.write(body)

        def _json(self, d, code: int = 200):
            s = json.dumps(d, default=lambda o: o.item() if hasattr(o, "item") else str(o))
            if "NaN" in s or "Infinity" in s:           # not JSON: a browser would refuse the whole reply
                s = json.dumps(json.loads(s, parse_constant=lambda c: None))
            self._send(code, s.encode(), "application/json")

        def _run(self, fn):
            """fn() -> the reply; anything wrong becomes a JSON error, never a dropped connection."""
            try:
                host = self.headers.get("Host")
                if host is not None and not _host_ok(host):
                    raise _Reject(403, "Open Conductor by this PC's IP address or name")
                d, code = fn(), 200
            except _Reject as e:
                code, d = e.args[0], {"error": e.args[1]}
            except ConnectionError:
                raise
            except Exception:
                traceback.print_exc()
                d, code = {"error": "Something went wrong in Conductor - its window on the PC says what"}, 500
            if d is not None:
                self._json(d, code)

        def _ready(self):
            if app["sess"] is None:
                self._json({"starting": True, "error": "Conductor is still starting"}, 503)
            return app["sess"] is not None

        def do_GET(self):
            path = self.path.split("?")[0]

            def go():
                if path in ("/", "/index.html"):
                    return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
                if path == "/status":
                    return status() if self._ready() else None
                raise _Reject(404, "No such page")
            self._run(go)

        def _body(self) -> dict:
            n = self.headers.get("Content-Length")
            if n is None:
                raise _Reject(411, "Content-Length is missing")
            if not (n.isascii() and n.isdigit()):
                raise _Reject(400, "Content-Length is not a number")
            n = int(n)
            try:
                raw = self.rfile.read(min(n, 16 * MAX_BODY))     # (read it even if refused: else Windows resets the line)
            except TimeoutError:
                raise _Reject(408, "The request never finished") from None
            if n > MAX_BODY:
                raise _Reject(413, "That's too long")
            try:
                d = json.loads(raw or b"{}")
            except (ValueError, RecursionError):
                d = None
            if not isinstance(d, dict):
                raise _Reject(400, "The request must be a JSON object")
            return d

        def do_POST(self):
            path = self.path.split("?")[0]

            def go():
                d = self._body()
                # browsers name the site a request comes from: only our own page may press buttons
                origin, host = self.headers.get("Origin"), self.headers.get("Host") or ""
                if (origin is not None and origin.lower().split("://")[-1] != host.lower()) or \
                        self.headers.get("Sec-Fetch-Site") == "cross-site":
                    raise _Reject(403, "Only Conductor's own page can do that")
                if path not in POSTS:
                    raise _Reject(404, "No such action")
                if not self._ready():
                    return None
                act(path, d)
                return status()
            self._run(go)

    return _Server((host, port), H)


def _conductor_at(port: int) -> bool:
    """Is it a Conductor page that already answers on this port?"""
    import http.client
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        c.request("GET", "/status")
        d = json.loads(c.getresponse().read(1 << 20))
        return isinstance(d, dict) and ("playlists" in d or "starting" in d)
    except (OSError, ValueError, http.client.HTTPException):
        return False
    finally:
        c.close()


def _lan_ip() -> str | None:
    """This PC's address on the network (asks Windows which way out it would use; sends nothing)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
    except OSError:
        return None


def _run_session(sess: Session) -> None:
    while True:                     # one bad tick must not end the music changes for the rest of the evening
        try:
            return sess.run()
        except Exception:
            traceback.print_exc()
            time.sleep(1.0)


def main(playlist: str | None = None, port: int = 8770, lan: bool = False, cache: str | None = None,
         browser: bool = True) -> None:
    import webbrowser
    page = f"http://127.0.0.1:{port}"
    app = {"sess": None}
    try:                                                # before anything heavy: a second start ends here
        srv = make_server(app, "0.0.0.0" if lan else "127.0.0.1", port)
    except (OSError, OverflowError) as e:
        if _conductor_at(port):
            print(f"Conductor standalone is already running: {page}"
                  + (" - to add --lan, close its window first." if lan else ""), flush=True)
            if browser:
                webbrowser.open(page)
            return
        print(f"Can't use port {port}: another program has it ({e}).\n"
              f"Close that program, or start with another port: --port {port + 1 if port < 65535 else 8771}", flush=True)
        raise SystemExit(1)
    sess = None
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True).start()
    try:
        print(f"Conductor standalone: {page} - loading your songs...", flush=True)
        if browser:
            webbrowser.open(page)                       # the page says "starting" until the session is there
        import conductor as _pkg
        _pkg.LIVE_APP = True        # as the game app: read the finished beat grids, never fit them on the GPU while playing
        # 2026-11-29: single-row model predictions on every core stalled each other under load (1.3 s each
        # while the game ran); one thread is 3x faster even lightly loaded
        try:
            os.environ["OMP_NUM_THREADS"] = "1"
            import sklearn.ensemble  # noqa: F401  (load OpenMP now so the limit applies)
            from threadpoolctl import threadpool_limits as _tpl
            _tpl(1)
        except Exception:
            pass
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sess = Session(playlist, cache or os.path.join(here, "cache"))
        threading.Thread(target=_run_session, args=(sess,), daemon=True).start()
        app["sess"] = sess
        print(f"Ready: {sess.msg or sess.playlist}", flush=True)
        if lan:
            ip = _lan_ip()
            print(f"On a phone or tablet on the same Wi-Fi: http://{ip or '<this PC IP address>'}:{port}", flush=True)
        print("Close this window (or press Ctrl+C) to stop.", flush=True)
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("Stopping.", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()
        if sess is not None:
            try:
                sess.close()
            except Exception as e:
                print("closing the player:", e, flush=True)
