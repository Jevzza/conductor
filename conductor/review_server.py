"""Local review server: serves review/ (page + assets) and the gameplay video with HTTP Range
support (so the browser can seek a multi-GB file), and saves pins posted by the page.

    python -m conductor.review_server <mission_dir_name> <video_path> [port]
    → http://127.0.0.1:8766/review.html?m=<mission_dir_name>
"""
from __future__ import annotations

import json
import mimetypes
import os
import re
import sys
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(HERE, "review")
MISSION = sys.argv[1] if len(sys.argv) > 1 else "m8"
VIDEO = sys.argv[2] if len(sys.argv) > 2 else ""
PORT = int(sys.argv[3]) if len(sys.argv) > 3 else 8766
PINS = os.path.join(ROOT, MISSION, "pins.json")
AB_ANSWERS = os.path.join(ROOT, "ab", "answers.json")
MOM_ANSWERS = os.path.join(ROOT, "moments", "answers.json")
HOOK_PICKS = os.path.join(ROOT, "hooks", "picks.json")
FILES = {"/pins": PINS, "/ab_answers": AB_ANSWERS, "/moments_answers": MOM_ANSWERS, "/hook_picks": HOOK_PICKS,
         "/gate_answers": os.path.join(ROOT, "gate", "answers.json")}   # 2026-12-25: the listening gate


LIVE = {"proc": None}
TWEAK = {"by": None, "n": 0}
import threading as _threading
_SAVE_LOCK = _threading.Lock()
_TWEAK_LOCK = _threading.Lock()


def _clean_answers(rows: list) -> list:
    """Trainer answers as saved by the page, minus accidents: the same set saved again within 5 s (a held or
    double-tapped Enter/0/9), and any answer listed in ab/removed.json (taken back so the set comes round again)."""
    from datetime import datetime
    try:
        gone = set(json.load(open(os.path.join(ROOT, "ab", "removed.json"), encoding="utf-8")))
    except Exception:
        gone = set()
    try:                                             # 2026-11-30: a hand-made fix was lost when the page saved its own list
        fix = json.load(open(os.path.join(ROOT, "ab", "corrections.json"), encoding="utf-8"))
    except Exception:
        fix = {}
    for a in rows:
        c = fix.get(a.get("at")) if isinstance(a, dict) and a.get("kind") == "quad" else None
        if c and c.get("quad") == (a.get("quad") or {}).get("id"):
            a["verdict"].update(c["verdict"])
            a["edited"] = c.get("why")
    def t(a):
        try:
            return datetime.fromisoformat(str(a.get("at")).replace("Z", "+00:00")).timestamp()
        except Exception:
            return None
    out = []
    for a in rows:
        if isinstance(a, dict) and a.get("at") in gone:
            continue
        if out and isinstance(a, dict) and a.get("kind") == "quad" and out[-1].get("kind") == "quad":
            qa, qb = (a.get("quad") or {}).get("id"), (out[-1].get("quad") or {}).get("id")
            ta, tb = t(a), t(out[-1])
            if qa and qa == qb and ta is not None and tb is not None and 0 <= ta - tb < 5:
                continue
        out.append(a)
    return out


def _feed_procs():
    """Background trainer renderers (trainer_feed.py) and everything they started (critic, ffmpeg)."""
    try:
        import psutil
    except ImportError:
        return []
    out = []
    for pr in psutil.process_iter(["cmdline"]):
        try:
            if any("trainer_feed.py" in c for c in (pr.info["cmdline"] or [])):
                out += [pr] + pr.children(recursive=True)
        except Exception:
            pass
    return out


def _tweak_render(body: dict) -> dict:
    """Pauses the background renderers while it works, so your tweak comes back in about a second."""
    paused = []
    for pr in _feed_procs():
        try:
            pr.suspend(); paused.append(pr)
        except Exception:
            pass
    try:
        return _tweak_render_now(body)
    finally:
        for pr in paused:
            try:
                pr.resume()
            except Exception:
                pass


def _tweak_render_now(body: dict) -> dict:
    """Trainer "Tweak": re-render one option of a set with per-lane volume / end changes."""
    sys.path.insert(0, HERE)
    import copy
    from conductor import ab, routes
    qid, k, tw = str(body["quad"]), int(body["k"]), dict(body.get("tweaks") or {})
    quads = json.load(open(os.path.join(ROOT, "ab", "quads.json"), encoding="utf-8"))
    q = next(x for x in quads if x["id"] == qid)
    with _TWEAK_LOCK:
        if TWEAK["by"] is None:
            TWEAK["by"] = {t.title: t for t in ab.training_library().tracks}
        r = copy.deepcopy(q["options"][k])
        if q.get("stretch"):
            r["stretch"] = q["stretch"]
        TWEAK["n"] += 1
        clip = f"ab/clips/{qid}_p{k}_tw{TWEAK['n']}_{int(time.time())}.mp3"
        if "plan" in tw:                            # lanes drawn on the page
            routes.TWEAKS = {"plan": {ln: [[float(x), float(g)] for x, g in pts] for ln, pts in tw["plan"].items()}}
        else:
            routes.TWEAKS = {ln: {kk: float(v) for kk, v in d.items() if kk in ("db", "end")} for ln, d in tw.items()}
        try:
            seams = routes.render(TWEAK["by"], r, os.path.join(ROOT, clip))
            plan = routes.LAST_PLAN
            muted = list(getattr(routes, "LAST_MUTED", []))
        finally:
            routes.TWEAKS = {}
    return {"clip": clip, "seams": seams, "plan": plan, "muted": muted}
LIVE_DIR = os.path.join(ROOT, "live")


def _live_stop():
    p = LIVE["proc"]
    if p is not None and p.poll() is None:
        import subprocess
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)   # replay + the app it runs
    LIVE["proc"] = None
    try:                                        # a hard kill skips the replay's own "stopped" write
        st = os.path.join(LIVE_DIR, "status.json")
        if os.path.exists(st):
            json.dump({"state": "stopped", "updated": time.time()}, open(st, "w", encoding="utf-8"))
    except (OSError, ValueError):
        pass
    if LIVE.get("saved"):                       # the app saved the live run's playlist as yours: undo
        try:
            from conductor import playlists
            playlists.set_current(LIVE["saved"])
        except Exception:
            pass


def _live_start(video_from: float, playlist: str = "Darktide II", job: dict | None = None):
    import subprocess
    _live_stop()
    try:
        sys.path.insert(0, HERE)
        from conductor import app as _app
        LIVE["saved"] = _app.load_config().get("playlist")
    except Exception:
        pass
    try:
        os.remove(os.path.join(LIVE_DIR, "status.json"))
    except OSError:
        pass
    args = ["--json", json.dumps(dict(job, **{"from": video_from}))] if job else [str(video_from), playlist]
    LIVE["proc"] = subprocess.Popen([sys.executable, "-m", "conductor.live_replay"] + args, cwd=HERE,
                                    env={k: v for k, v in dict(os.environ, PYTHONIOENCODING="utf-8").items() if k != "CONDUCTOR_LIVE_PLAYER"},
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


_SONGV = {}


def _song_view(path: str) -> dict:
    """2026-12-11 watch page: one song, whole: its stem envelopes (drums / bass / top, 8 per second, 0..1) from the
    decoded-stem cache, its sections with the state machine's tier + energy, its downbeats and hooks."""
    if path in _SONGV:
        return _SONGV[path]
    import numpy as np
    sys.path.insert(0, HERE)
    from conductor.analysis import cache_key
    from conductor.nn import gpu_routes as GR
    from conductor.nn.wave import WAV_DIR, SR
    key = cache_key(path)
    out = {"path": path, "key": key, "title": os.path.splitext(os.path.basename(path))[0]}
    f = os.path.join(WAV_DIR, key + ".npy")
    if os.path.exists(f):
        a = np.load(f, mmap_mode="r")
        hop = SR // 8
        n = a.shape[1] // hop
        env = []
        for i in range(3):                          # drums, bass, top (other)
            x = np.asarray(a[i, :n * hop], np.float32).reshape(n, hop)
            r = np.sqrt((x * x).mean(1) + 1e-9)
            env.append(r)
        top = max(float(np.percentile(np.concatenate(env), 99.5)), 1e-6)
        out["env"] = [[round(float(v), 3) for v in np.clip(e / top, 0, 1)] for e in env]
        out["hz"] = 8
        out["len"] = round(n / 8, 2)
    st = GR.struct().get(key)
    if st:
        out["sec"] = [[round(float(x[0]), 2), round(float(x[1]), 2), x[2], round(float(x[3]), 3)] for x in st["sec"]]
        out["db"] = [round(float(x), 2) for x in st["db"]]
        out["hooks"] = [[round(float(h[0]), 2), round(float(h[1]), 2)] for h in st.get("hooks") or []]
        out.setdefault("len", round(float(st.get("len") or 0), 2))
    _SONGV[path] = out
    return out


class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=ROOT, **k)

    def log_message(self, *a):
        pass

    def end_headers(self):                           # 2026-12-01: a reload kept running the browser's cached old page
        if self.path.split("?")[0].endswith(".html"):
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _send_file(self, path, ctype):
        size = os.path.getsize(path)
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)", rng)
            if m:
                if m.group(1):
                    start = int(m.group(1))
                if m.group(2):
                    end = min(int(m.group(2)), size - 1)
                if start >= size:                        # nothing new yet (the page reads the growing trace this way)
                    self.send_response(416); self.send_header("Content-Length", "0"); self.end_headers()
                    return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
                left -= len(chunk)

    def _send_growing(self, path, size, running):
        """2026-12-18: a take still being made (mark_audition._StreamWav): its full size is known from the start; a range
        past what is on disk yet is held until the render writes it (or stops)."""
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)", rng)
            if m and m.group(1):
                start = int(m.group(1))
            if m and m.group(2):
                end = min(int(m.group(2)), size - 1)
            if start >= size:
                self.send_response(416); self.send_header("Content-Length", "0"); self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", "audio/wav"); self.send_header("Accept-Ranges", "bytes"); self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        pos, idle = start, 0.0
        while pos <= end:
            chunk = b""
            try:
                with open(path, "rb") as f:                # opened per read: never holds the file the render writes
                    f.seek(pos)
                    chunk = f.read(min(1 << 18, end - pos + 1))
            except OSError:
                pass
            if chunk:
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
                pos += len(chunk)
                idle = 0.0
                continue
            if not running() or idle > 60.0:               # it stopped short: pad with silence so the length holds
                try:
                    self.wfile.write(b"\0" * (end - pos + 1))
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
                return
            time.sleep(0.05)
            idle += 0.05

    def _mark(self, route, body=None):
        """2026-12-16 mission marking (review/mark.html): the missions that have footage, one mission's game + music
        timeline, its footage, and saving the marks (review/marks/<recording>_m<mission>.json)."""
        from urllib.parse import parse_qs, urlparse
        sys.path.insert(0, HERE) if HERE not in sys.path else None
        from conductor import mark_data
        q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
        try:
            if route == "/mark_video":
                return self._send_file(mark_data.video_path(q.get("rec", ""), int(q.get("m", 0))), "video/mp4")
            if route == "/mark_missions":
                out = mark_data.missions()
            elif route == "/mark_data":
                out = mark_data.mission(q.get("rec", ""), int(q.get("m", 0)))
            else:
                with _SAVE_LOCK:
                    out = mark_data.save_marks(body or {})
            code = 200
        except (ValueError, KeyError, TypeError) as e:
            out, code = {"error": str(e)}, 400
        except Exception as e:
            import traceback
            traceback.print_exc()
            out, code = {"error": str(e)}, 500
        data = json.dumps(out, default=float).encode()
        if len(data) > 2000 and "gzip" in (self.headers.get("Accept-Encoding") or ""):
            import gzip
            data, enc = gzip.compress(data, 5), "gzip"
        else:
            enc = None
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Cache-Control", "no-store")
        if enc:
            self.send_header("Content-Encoding", enc)
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def _audition(self, route, body=None):
        """2026-12-16 mission marking, audition (conductor/mark_audition.py): Conductor plays the mission with the marks
        as orders. Start the render (its own low-priority process, one at a time), its progress, the audio, verdicts."""
        from urllib.parse import parse_qs, urlparse
        sys.path.insert(0, HERE) if HERE not in sys.path else None
        from conductor import mark_audition as MA
        q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
        try:
            if route == "/mark_audition_audio":
                tag = MA.SPOT if q.get("tag") == MA.SPOT else ""
                if q.get("live"):                          # the take being made: play it while it grows
                    lv = MA.live_audio(q.get("rec", ""), int(q.get("m", 0)), tag)
                    if lv is not None and os.path.exists(lv[0]):
                        return self._send_growing(*lv)
                return self._send_file(MA.audio_path(q.get("rec", ""), int(q.get("m", 0)), tag), "audio/wav")
            if route == "/mark_spot_status":            # 2026-12-18: the re-play around the last mark put down
                rec, mi = q.get("rec", ""), int(q.get("m", 0))
                out = {"job": MA.spot_status(rec, mi), "audition": MA.view(rec, mi, MA.SPOT)}
            elif route == "/mark_audition_status":
                rec, mi = q.get("rec", ""), int(q.get("m", 0))
                out = {"job": MA.job_status(rec, mi), "audition": MA.view(rec, mi), "verdicts": MA.load_verdicts(rec, mi), "playlists": MA.playlists()}
            elif route == "/mark_spot":
                out = MA.start_spot(body or {})
            elif route == "/mark_audition":
                out = MA.start_job(body or {})
            elif route == "/mark_audition_stop":
                out = MA.stop_job()
            else:
                with _SAVE_LOCK:
                    out = MA.save_verdict(body or {})
            code = 200
        except (ValueError, KeyError, TypeError) as e:
            out, code = {"error": str(e)}, 400
        except Exception as e:
            import traceback
            traceback.print_exc()
            out, code = {"error": str(e)}, 500
        data = json.dumps(out, default=float).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        if self.path.split("?")[0] in ("/mark_missions", "/mark_data", "/mark_video"):
            return self._mark(self.path.split("?")[0])
        if self.path.split("?")[0] in ("/mark_audition_status", "/mark_audition_audio", "/mark_spot_status"):
            return self._audition(self.path.split("?")[0])
        if self.path.split("?")[0] == "/live_status":
            st = {}
            try:
                st = json.load(open(os.path.join(LIVE_DIR, "status.json"), encoding="utf-8"))
            except (OSError, ValueError):
                st = {"state": "starting" if LIVE["proc"] is not None and LIVE["proc"].poll() is None else "idle"}
            try:
                st["log"] = open(os.path.join(LIVE_DIR, "app.log"), encoding="utf-8").read().splitlines()[-(60 if "few" in self.path else 400):]
            except OSError:
                st["log"] = []
            st["now"] = time.time()
            body = json.dumps(st).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            return
        if self.path.split("?")[0] == "/live_audio":     # 2026-12-12: the live sound for a browser on another computer
            from urllib.parse import parse_qs, urlparse
            q = parse_qs(urlparse(self.path).query)
            pcm, body, meta = os.path.join(LIVE_DIR, "audio.pcm"), b"", {}
            try:
                meta = json.load(open(pcm + ".json", encoding="utf-8"))
                a, n = max(0, int((q.get("from") or ["0"])[0])), min(44100 * 6, int((q.get("n") or ["44100"])[0]))
                with open(pcm, "rb") as f:
                    f.seek(a * 4)
                    body = f.read(n * 4)
                body = body[:len(body) // 4 * 4]
                if q.get("opus"):                        # slow links: about a tenth of the size; whole segments only
                    import subprocess
                    body = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "s16le", "-ar", "44100", "-ac", "2", "-i", "-",
                                           "-c:a", "libopus", "-b:a", "128k", "-f", "ogg", "-"], input=body, capture_output=True,
                                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout if len(body) == n * 4 else b""
            except (OSError, ValueError):
                body = b""
            self.send_response(200); self.send_header("Content-Type", "application/octet-stream")
            self.send_header("X-T0", str(meta.get("t0", 0))); self.send_header("X-SR", str(meta.get("sr", 0)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            return
        if self.path.split("?")[0] == "/song_view":
            from urllib.parse import parse_qs, urlparse
            want = (parse_qs(urlparse(self.path).query).get("path") or [""])[0]
            try:
                body = json.dumps(_song_view(want) if os.path.isfile(want) else {"error": "no such song"}).encode()
            except Exception as e:
                body = json.dumps({"error": str(e)}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            return
        if self.path.split("?")[0] == "/video":
            return self._send_file(VIDEO, "video/mp4")
        if self.path.split("?")[0] == "/src_video":     # 2026-12-05: moment sets play the original OBS file at a timecode
            from urllib.parse import parse_qs, urlparse
            want = (parse_qs(urlparse(self.path).query).get("f") or [""])[0]
            try:
                vids = json.load(open(os.path.join(ROOT, "ab", "videos.json"), encoding="utf-8"))
                ok = {e["video"] for k, v in vids.items() if not k.startswith("_") for e in v}
                for line in open(os.path.join(HERE, "recordings", "obs.jsonl"), encoding="utf-8"):
                    ok.add(json.loads(line).get("file"))
            except (OSError, ValueError):
                ok = set()
            if want in ok and os.path.isfile(want):
                return self._send_file(want, "video/mp4")
            self.send_error(404)
            return
        if self.path.split("?")[0] in FILES:
            f = FILES[self.path.split("?")[0]]
            body = open(f, "rb").read() if os.path.exists(f) else b"[]"
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            return
        p = self.translate_path(self.path)               # decodes %20 and stays inside review/
        if os.path.isfile(p) and self.headers.get("Range"):
            return self._send_file(p, mimetypes.guess_type(p)[0] or "application/octet-stream")
        if p.endswith(".json") and os.path.isfile(p) and "gzip" in (self.headers.get("Accept-Encoding") or ""):
            import gzip
            body = gzip.compress(open(p, "rb").read(), 5)
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            return
        return super().do_GET()

    def do_POST(self):
        route = self.path.split("?")[0]
        if route == "/mark_save":
            n = int(self.headers.get("Content-Length", 0))
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                body = {}
            return self._mark(route, body)
        if route in ("/mark_audition", "/mark_audition_stop", "/mark_verdict", "/mark_spot"):
            n = int(self.headers.get("Content-Length", 0))
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                body = {}
            return self._audition(route, body)
        if route in ("/live_start", "/live_stop", "/live_volume"):
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            if "volume" in body:
                os.makedirs(LIVE_DIR, exist_ok=True)
                open(os.path.join(LIVE_DIR, "volume.txt"), "w").write(str(float(body["volume"])))
            if route == "/live_volume":
                self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"{}")
                return
            job = None
            if body.get("rec"):                    # the watch page (2026-12-11): which recording / video / net
                rec = os.path.join(HERE, "recordings", os.path.basename(str(body["rec"])))
                mdl = os.path.join(HERE, "models", os.path.basename(str(body.get("model") or "conductor_net.pt")))
                job = {"rec": rec, "vt0": float(body.get("vt0", 0)), "model": mdl, "playlist": str(body.get("playlist") or ""),
                       "stream": bool(body.get("stream"))}
            _live_start(float(body.get("from", 0)), str(body.get("playlist") or "Darktide II"), job) if route == "/live_start" else _live_stop()
            self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"{}")
            return
        if route == "/ab_tweak":
            n = int(self.headers.get("Content-Length", 0))
            try:
                out = _tweak_render(json.loads(self.rfile.read(n) or b"{}"))
                code = 200
            except Exception as e:
                import traceback
                traceback.print_exc()
                out, code = {"error": str(e)}, 500
            body = json.dumps(out, default=float).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            return
        if route not in FILES:
            self.send_response(404); self.end_headers(); return
        target = FILES[route]
        n = int(self.headers.get("Content-Length", 0))
        pins = json.loads(self.rfile.read(n) or b"[]")
        if route == "/ab_answers" and isinstance(pins, list):
            pins = _clean_answers(pins)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        tmp = target + f".tmp{_threading.get_ident()}"   # own temp file: two overlapping saves can't trip each other
        with _SAVE_LOCK:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(pins, fh, indent=1)
            for attempt in range(60):               # Windows: a reader (e.g. a trainer renderer) can hold it briefly
                try:
                    os.replace(tmp, target)
                    break
                except PermissionError:
                    time.sleep(0.05 * (1 + attempt // 10))
            else:
                self.send_response(503); self.end_headers(); return
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(b'{"ok":true}')


if __name__ == "__main__":
    print(f"review: http://127.0.0.1:{PORT}/review.html?m={MISSION}", flush=True)

    def _warm():                                    # the trainer's Tweak renders fast from the first one
        try:
            sys.path.insert(0, HERE)
            from conductor import ab
            with _TWEAK_LOCK:
                if TWEAK["by"] is None:
                    TWEAK["by"] = {t.title: t for t in ab.training_library().tracks}
        except Exception as e:
            print("tweak warm-up:", e, flush=True)
    _threading.Thread(target=_warm, daemon=True).start()
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
