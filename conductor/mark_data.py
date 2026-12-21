"""Mission marking (review/mark.html): what the page needs about one recorded mission, and where its marks are kept.

The user watches a mission's footage and marks the instants where the music should do something. This module finds
the footage for each recorded mission, lines the footage up with the telemetry recording's clock, and hands the page
the game's side (crowd level, game moments) and Conductor's side (what the music actually did) on that one clock.

Clocks
  t        the telemetry recording's clock (the "t" of every line in recordings/darktide_*.jsonl) - what the net sees
  wall     the computer's clock (the player's action logs and cache/live/changes.jsonl are stamped with it)
  video_t  seconds into the footage file

  wall = t + game_off      game_off = (the recording file's last write) - (its last t). The mod writes t with four
                           digits, so one file pins game_off to +-0.5 s (after 1000 s of game clock; +-5 s after
                           10000 s). Every file of the same game run shares the clock, so together they pin it
                           much tighter (clock_off below).
  t    = vt0 + video_t     vt0 = the game clock at the footage's first frame (same meaning as review/ab/videos.json)

Footage start: a hand-aligned vt0 from review/ab/videos.json wins. Otherwise the file's own start (its last write
minus its length), moved by LEAD_S, and - when the footage has the music in it - fitted to the music the player
logged (loudness of every audio block against the loudness of the footage's sound; good to a few hundredths).
Conductor's moves are drawn where they are heard in the footage; game events are good to about half a second
(the recording's own clock is written to the whole second).

Footage folders (first found wins per file): CONDUCTOR_FOOTAGE (folders, os.pathsep between them), config.json
"footage_dir", the folders of files already listed in recordings/obs.jsonl and review/ab/videos.json, and OBS's own
recording folder from its profile.

Nothing here uses the GPU; the only outside program is ffprobe / ffmpeg (length of a file; 3 min of sound for the fit).
"""
from __future__ import annotations

import bisect
import glob
import json
import os
import re
import subprocess
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REC = os.path.join(HERE, "recordings")
MARKS = os.path.join(HERE, "review", "marks")
CACHE = os.path.join(HERE, "cache", "mark")
SESS = os.path.join(HERE, "cache", "live", "sessions")
CHANGES = os.path.join(HERE, "cache", "live", "changes.jsonl")
SR = 44100
LEAD_S = -1.2             # music the player logged at wall W sits in the footage at W - (file start) - LEAD_S
                          # (the fit on seven 2026-12-14 / 15 files: -1.18..-1.22 s; used when there is no fit)
AUDIO_LAG_S = 0.25        # the player's output delay: a logged action is heard this much later. So the first frame
                          # is at (file start) + LEAD_S + AUDIO_LAG_S on the wall clock. Checked against subtitles of
                          # seven voice lines in three missions: game events land within +-0.25 s of the footage.
MIN_MISSION_S = 300.0     # as moments._missions
MIN_OVERLAP_S = 120.0     # footage must cover this much of a mission
NAME_RE = re.compile(r"^(\d{4})-(\d\d)-(\d\d) (\d\d)-(\d\d)-(\d\d)\.mp4$")
REC_RE = re.compile(r"^darktide_[0-9A-Za-z_\-]+$")
KINDS = ("hit", "drop", "build", "calm", "song", "nothing", "keep", "wrong")   # nothing = no music; keep = leave it as it is
REASONS = ("too early", "too late", "wrong kind", "should not have happened")
HIT_WHY = ("special killed", "monster killed", "elite killed", "blast or ability", "other")   # why a hit mark (field "why")
_LOCK = threading.Lock()
_NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


# ── small disk caches ───────────────────────────────────────────────────────────────────────────────────────
def _jload(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _jsave(path, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".tmp{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    for attempt in range(40):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)


def _stamp(path) -> str:
    s = os.stat(path)
    return f"{s.st_size}|{s.st_mtime:.3f}"


# ── footage ─────────────────────────────────────────────────────────────────────────────────────────────────
def footage_dirs() -> list:
    out = [d for d in (os.environ.get("CONDUCTOR_FOOTAGE") or "").split(os.pathsep) if d]
    cfg = _jload(os.path.join(HERE, "config.json"), {})
    fd = cfg.get("footage_dir")
    out += [fd] if isinstance(fd, str) else list(fd or [])
    try:
        for line in open(os.path.join(REC, "obs.jsonl"), encoding="utf-8"):
            f = (json.loads(line).get("file") or "")
            if f:
                out.append(os.path.dirname(f))
    except (OSError, ValueError):
        pass
    for k, v in _jload(os.path.join(HERE, "review", "ab", "videos.json"), {}).items():
        if not k.startswith("_"):
            out += [os.path.dirname(e["video"]) for e in v if e.get("video")]
    import configparser
    for ini in glob.glob(os.path.join(os.path.expandvars("%APPDATA%"), "obs-studio", "basic", "profiles", "*", "basic.ini")):
        c = configparser.ConfigParser(strict=False, interpolation=None)
        try:
            c.read(ini, encoding="utf-8-sig")
            adv = c.get("Output", "Mode", fallback="Simple").lower() == "advanced"
            out.append(c.get("AdvOut", "RecFilePath") if adv else c.get("SimpleOutput", "FilePath"))
        except Exception:
            pass
    seen, dirs = set(), []
    for d in out:
        d = os.path.normpath(d.replace("\\\\", "\\")) if d else ""
        if d and d.lower() not in seen and os.path.isdir(d):
            seen.add(d.lower())
            dirs.append(d)
    return dirs


def videos() -> list:
    """[{path, name, start (wall of the file's own start), dur}] - OBS mission files (5 min or longer), oldest first."""
    cpath = os.path.join(CACHE, "videos.json")
    with _LOCK:
        cache = _jload(cpath, {})
        out, dirty = [], False
        for d in footage_dirs():
            for f in glob.glob(os.path.join(d, "*.mp4")):
                m = NAME_RE.match(os.path.basename(f))
                try:
                    if not m or os.path.getsize(f) < 50e6:
                        continue
                    key = f"{f}|{_stamp(f)}"
                    if key not in cache:
                        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f],
                                           capture_output=True, text=True, creationflags=_NOWIN)
                        cache[key] = float(r.stdout.strip() or 0)
                        dirty = True
                    dur = cache[key]
                    named = time.mktime(tuple(int(x) for x in m.groups()) + (0, 0, -1))
                    start = os.path.getmtime(f) - dur
                    if dur < 300 or abs(start - named) > 15:      # a copy or a re-cut: its times mean nothing
                        continue
                    out.append({"path": f, "name": os.path.basename(f), "start": start, "dur": dur})
                except (OSError, ValueError):
                    continue
        if dirty:
            _jsave(cpath, cache)
    return sorted(out, key=lambda v: v["start"])


def _hand_aligned() -> dict:
    """{recording file name: [{video, vt0, dur}]} from review/ab/videos.json (set by hand, never changed here)."""
    return {k: v for k, v in _jload(os.path.join(HERE, "review", "ab", "videos.json"), {}).items() if not k.startswith("_")}


# ── recordings ──────────────────────────────────────────────────────────────────────────────────────────────
def _rec_path(rec: str) -> str:
    if not REC_RE.match(rec or ""):
        raise ValueError("no such recording")
    p = os.path.join(REC, rec + ".jsonl")
    if not os.path.isfile(p):
        raise ValueError("no such recording")
    return p


def _t_of(line: str):
    m = re.search(r'"t":(-?[0-9.]+(?:[eE][+-]?[0-9]+)?)', line)
    return float(m.group(1)) if m else None


def _rec_ends(path):
    """(first t, last t) reading only the head and the tail."""
    with open(path, "rb") as f:
        head = f.read(4000).decode("utf-8", "ignore")
        f.seek(max(0, os.path.getsize(path) - 4000))
        tail = f.read().decode("utf-8", "ignore")
    a = next((t for t in map(_t_of, head.splitlines()) if t is not None), None)
    b = next((t for t in map(_t_of, reversed(tail.splitlines())) if t is not None), None)
    return a, b


_CHG = {"stamp": None, "rows": [], "walls": []}


def _changes() -> list:
    """cache/live/changes.jsonl: every song change / in-song jump the app made, with wall + game clock."""
    try:
        st = _stamp(CHANGES)
    except OSError:
        return []
    if _CHG["stamp"] != st:
        rows = []
        for line in open(CHANGES, encoding="utf-8", errors="replace"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r.get("wall"), (int, float)) and not r.get("forced"):   # a downvote's change is the player's, not the net's
                rows.append(r)
        rows.sort(key=lambda r: r["wall"])
        _CHG.update(stamp=st, rows=rows, walls=[r["wall"] for r in rows])
    return _CHG["rows"]


def _changes_between(w0, w1) -> list:
    rows = _changes()
    return rows[bisect.bisect_left(_CHG["walls"], w0):bisect.bisect_right(_CHG["walls"], w1)]


def rec_info(rec: str) -> dict:
    """{first, last, game_off, off_n, missions: [[t0, t1]], names: [...]} for one recording (cached on disk).
    game_off None = the file's times can't be trusted (a renamed copy) and no logged change falls inside it."""
    path = _rec_path(rec)
    cpath = os.path.join(CACHE, "recs.json")
    st = _stamp(path)
    with _LOCK:
        cache = _jload(cpath, {})
    if cache.get(rec, {}).get("stamp") == st:
        return dict(cache[rec], **clock_off(rec))
    first, last = _rec_ends(path)
    info = {"stamp": st, "first": first, "last": last, "missions": [], "names": []}
    if first is None or last is None:
        return dict(info, game_off=None, off_tol=None, off_n=0)
    # mission stretches, as moments._missions (music_game_state == mission, 5 min or longer)
    cur, t0, names = None, None, []
    for line in open(path, encoding="utf-8", errors="replace"):
        if '"music_game_state"' in line:
            try:
                o = json.loads(line)
            except ValueError:
                continue
            if o.get("k") != "state" or o.get("group") != "music_game_state" or not isinstance(o.get("t"), (int, float)):
                continue
            v, t = o.get("value"), float(o["t"])
            if v == "mission" and cur != "mission":
                t0 = t
            elif v != "mission" and cur == "mission" and t0 is not None and t - t0 >= MIN_MISSION_S:
                info["missions"].append([t0, t])
            cur = v
        elif '"event":"mission"' in line:
            try:
                o = json.loads(line)
                names.append([float(o["t"]), str(o.get("name") or "")])
            except (ValueError, KeyError, TypeError):
                pass
    if cur == "mission" and t0 is not None and last - t0 >= MIN_MISSION_S:
        info["missions"].append([t0, last])
    info["names"] = [next((n for t, n in reversed(names) if t <= b), "") for a, b in info["missions"]]
    with _LOCK:
        cache = _jload(cpath, {})
        cache[rec] = info
        _jsave(cpath, cache)
    return dict(info, **clock_off(rec))


def _t_step(t: float) -> float:
    """How coarse the mod's four-digit game clock is at t."""
    return 10.0 if t >= 10000 else 1.0 if t >= 1000 else 0.1 if t >= 100 else 0.01


_ENDS = {}


def _all_ends() -> dict:
    """{recording: (first t, last t, last write, size)} of every recording; copies of a session are left out (the
    app's own date-stamped file, or the oldest, stands for it)."""
    rows = []
    for path in glob.glob(os.path.join(REC, "darktide_*.jsonl")):
        try:
            st = _stamp(path)
            if _ENDS.get(path, (None,))[0] != st:
                _ENDS[path] = (st, _rec_ends(path), os.path.getmtime(path), os.path.getsize(path))
            (a, b), mt, size = _ENDS[path][1:]
            if a is not None and b is not None:
                rows.append((not re.search(r"_\d{6}\.jsonl$", path), mt, os.path.basename(path)[:-len(".jsonl")], a, b, size))
        except OSError:
            continue
    out, seen = {}, set()
    for _, mt, rec, a, b, size in sorted(rows):
        if (size, a, b) not in seen:
            seen.add((size, a, b))
            out[rec] = (a, b, mt, size)
    return out


def clock_off(rec: str) -> dict:
    """{game_off, off_tol, off_n}: wall = t + game_off, good to +-off_tol, from off_n files of the same game run.
    Each file says game_off = (last write) - (last t) +- half a clock step; the run's files must all agree."""
    ends = _all_ends()
    if rec not in ends:                                   # a copy: the times of the file it copies
        try:
            a, b = _rec_ends(_rec_path(rec))
            size = os.path.getsize(_rec_path(rec))
        except (OSError, ValueError):
            return {"game_off": None, "off_tol": None, "off_n": 0}
        rec = next((r for r, e in ends.items() if (e[3], e[0], e[1]) == (size, a, b)), None)
        if rec is None:
            return {"game_off": None, "off_tol": None, "off_n": 0}
    a, b, mt, _ = ends[rec]
    own, h = mt - b, _t_step(b) / 2
    lo, hi, n = own - h, own + h, 1
    for r, (a2, b2, mt2, _) in sorted(ends.items(), key=lambda kv: _t_step(kv[1][1])):
        s2, h2 = mt2 - b2, _t_step(b2) / 2
        if r == rec or abs(s2 - own) > h + h2 + 0.3:      # another game run (or a clock that slipped)
            continue
        lo2, hi2 = max(lo, s2 - h2), min(hi, s2 + h2)
        if hi2 - lo2 >= 0.02:
            lo, hi, n = lo2, hi2, n + 1
    off = (lo + hi) / 2
    # proof the file's time is the session's own (not a later copy): changes the app logged then, on the same clock
    seen = sum(1 for r in _changes_between(off + a - 5, off + b + 5)
               if isinstance(r.get("game_t"), (int, float)) and -h - 1 <= r["wall"] - r["game_t"] - off <= h + 6)
    return {"game_off": round(off, 3), "off_tol": round((hi - lo) / 2, 2), "off_n": n, "off_seen": seen}


# ── the player's action logs ────────────────────────────────────────────────────────────────────────────────
_SESS = {}


def _sessions() -> list:
    """[(stamp, first wall, last wall)] of cache/live/sessions/*.actions.jsonl."""
    out = []
    for f in glob.glob(os.path.join(SESS, "*.actions.jsonl")):
        try:
            st = _stamp(f)
            if _SESS.get(f, (None,))[0] != st:
                with open(f, "rb") as fh:
                    a = json.loads(fh.readline().decode("utf-8", "ignore"))["wall"]
                    fh.seek(max(0, os.path.getsize(f) - 200000))
                    tail = fh.read().decode("utf-8", "ignore").strip().splitlines()
                    b = float(re.search(r'"wall": ?([0-9.]+)', tail[-1]).group(1))
                _SESS[f] = (st, float(a), b)
            out.append((os.path.basename(f)[:-len(".actions.jsonl")], _SESS[f][1], _SESS[f][2]))
        except Exception:
            continue
    return sorted(out, key=lambda s: s[1])


def _actions(stamp: str) -> list:
    return [json.loads(l) for l in open(os.path.join(SESS, stamp + ".actions.jsonl"), encoding="utf-8") if l.strip()]


# ── footage start, fitted to the logged music ───────────────────────────────────────────────────────────────
def _hp(v, k):
    v = np.log(np.asarray(v, np.float64) + 1e-3)
    v = v - np.convolve(v, np.ones(k) / k, "same")
    return (v - v.mean()) / (v.std() + 1e-9)


def _fit_window(video: str, vstart: float, ss: float, bw, br, dur: float = 180.0):
    """Best lead (s) so the logged music loudness lines up with the footage's sound over [ss, ss+dur]. (lead, peak, rival)."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{ss:.2f}", "-t", f"{dur:.2f}", "-i", video, "-vn", "-ac", "1",
                          "-ar", "8000", "-f", "s16le", "-threads", "1", "-"], capture_output=True, creationflags=_NOWIN).stdout
    x = np.frombuffer(raw[:len(raw) // 2 * 2], np.int16).astype(np.float32) / 32768.0
    H = 0.05
    hop = int(8000 * H)
    n = len(x) // hop
    if n < 600:
        return None
    ve = _hp(np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1)), int(3 / H))
    base = vstart + ss + np.arange(n) * H + H / 2
    res = []
    for lead in np.arange(-6.0, 4.0001, 0.02):
        me = np.interp(base + lead, bw, br, left=0.0, right=0.0)
        if float(me.max()) <= 0:
            continue
        res.append((float((_hp(me, int(3 / H)) * ve).mean()), float(lead)))
    if not res:
        return None
    peak, lead = max(res)
    rival = max((c for c, l in res if abs(l - lead) > 0.4), default=0.0)
    return round(lead, 2), round(peak, 3), round(rival, 3)


def music_fit(v: dict) -> dict:
    """{"lead": s, "peak": .., "ok": bool} for one footage file: where its first frame is on the wall clock,
    from the music in its sound. Cached; ok False = no music in the footage or no action log for that time."""
    cpath = os.path.join(CACHE, "sync.json")
    key = f"{v['name']}|{v['dur']:.2f}|{v['start']:.2f}"
    with _LOCK:
        cache = _jload(cpath, {})
    if key in cache:
        return cache[key]
    out = {"ok": False, "why": "no player log for this footage"}
    sess = [s for s in _sessions() if min(s[2], v["start"] + v["dur"]) - max(s[1], v["start"]) > 400]
    if sess:
        stamp, w0, w1 = max(sess, key=lambda s: min(s[2], v["start"] + v["dur"]) - max(s[1], v["start"]))
        acts = _actions(stamp)
        bp = os.path.join(SESS, stamp + ".blocks.bin")
        bl = np.fromfile(bp, dtype=[("n", "<u4"), ("rms", "<f4")]) if os.path.exists(bp) else np.zeros(0)
        if len(bl) > 1000 and len(acts) > 10:
            af = np.array([a["f"] for a in acts], np.float64)
            aw = np.array([a["wall"] for a in acts], np.float64)
            f0 = np.concatenate([[0.0], np.cumsum(bl["n"].astype(np.float64))[:-1]])
            bw = np.interp(f0, af, aw)                       # wall of every audio block, through the logged actions
            keep = np.concatenate([[True], np.diff(bw) > 0])
            bw, br = bw[keep], bl["rms"][keep].astype(np.float64)
            a, b = max(w0, v["start"]) - v["start"] + 30, min(w1, v["start"] + v["dur"]) - v["start"] - 30
            fits = [_fit_window(v["path"], v["start"], a + (b - a - 180) * q, bw, br) for q in (0.2, 0.5, 0.8)] if b - a > 400 else []
            fits = [f for f in fits if f and f[1] >= 0.2]
            # three separate 3 min stretches; the same lead (within 0.1 s) from two or more is no accident
            good = max(([g for g in fits if abs(g[0] - f[0]) <= 0.1] for f in fits), key=len, default=[])
            if len(good) >= 2:
                leads = [g[0] for g in good]
                out = {"ok": True, "lead": round(sum(leads) / len(leads), 2), "peak": min(g[1] for g in good),
                       "spread": round(max(leads) - min(leads), 2), "agree": len(good), "session": stamp}
            else:
                out = {"ok": False, "why": "the footage's sound does not match the logged music", "fits": fits}
    with _LOCK:
        cache = _jload(cpath, {})
        cache[key] = out
        _jsave(cpath, cache)
    return out


# ── missions that have footage ──────────────────────────────────────────────────────────────────────────────
ROUGH = os.path.join(HERE, "review", "marks_rough")   # 2026-12-18: the marker's guesses (conductor/nn/marker.py rough)


def _rough(rec: str, mission: int) -> list:
    """The marker's rough marks for this mission (also under the name of a same-size copy of the recording)."""
    names = [rec]
    try:
        sz = os.path.getsize(_rec_path(rec))
        names += [os.path.basename(p)[:-6] for p in sorted(glob.glob(os.path.join(REC, "darktide_*.jsonl")))
                  if os.path.basename(p)[:-6] != rec and os.path.getsize(p) == sz]
    except OSError:
        pass
    for n in names:
        d = _jload(os.path.join(ROUGH, f"{n}_m{int(mission)}.json"), None)
        if d is not None:
            return d.get("marks") or []
    return []


def _rough_left(rec: str, mission: int, saved: dict) -> list:
    """Rough marks still to look at: not deleted, and not already taken over as one of the user's marks."""
    gone = set(saved.get("rough_dismissed") or []) | {m.get("id") for m in saved.get("marks") or []}
    return [m for m in _rough(rec, mission) if m.get("id") not in gone]


def _marks_path(rec: str, mission: int) -> str:
    _rec_path(rec)
    return os.path.join(MARKS, f"{rec}_m{int(mission)}.json")


def _pick_video(rec: str, info: dict, mission: int, vids: list):
    """The footage that covers most of this mission: (video dict, hand-aligned vt0 or None)."""
    a, b = info["missions"][mission]
    best = None
    for e in _hand_aligned().get(rec + ".jsonl", []):
        ov = min(b, e["vt0"] + e["dur"]) - max(a, e["vt0"])
        if ov >= MIN_OVERLAP_S and os.path.isfile(e["video"]) and (best is None or ov > best[0]):
            best = (ov, {"path": e["video"], "name": os.path.basename(e["video"]), "start": None, "dur": float(e["dur"])}, float(e["vt0"]))
    if best is None and info.get("game_off") is not None and info.get("off_seen", 0) >= 3:
        wa, wb = a + info["game_off"], b + info["game_off"]
        for v in vids:
            ov = min(wb, v["start"] + v["dur"]) - max(wa, v["start"])
            if ov >= MIN_OVERLAP_S and (best is None or ov > best[0]):
                best = (ov, v, None)
    return (best[1], best[2]) if best else (None, None)


def missions() -> list:
    """Every recorded mission that has footage, newest first."""
    vids = videos()
    out, hand_recs, seen = [], _hand_aligned(), set()
    ends = _all_ends()
    names = [k[:-len(".jsonl")] for k in hand_recs if os.path.isfile(os.path.join(REC, k))] + sorted(ends)
    for rec in names:                                  # a session saved under two names: the hand-aligned one stands
        try:
            path = _rec_path(rec)
            a, b = _rec_ends(path)
            if a is None or b is None or b - a < MIN_MISSION_S:
                continue
            same = (os.path.getsize(path), a, b)
            if same in seen:
                continue
            seen.add(same)
            mt = ends[rec][2] if rec in ends else os.path.getmtime(path)
            near = any(v["start"] - 120 < mt and mt - (b - a) < v["start"] + v["dur"] + 120 for v in vids)
            if not near and rec + ".jsonl" not in hand_recs:
                continue
            info = rec_info(rec)
        except (OSError, ValueError):
            continue
        for i, (t0, t1) in enumerate(info["missions"]):
            v, hand = _pick_video(rec, info, i, vids)
            if v is None or (i < len(info["names"]) and info["names"][i].startswith("hub")):   # the ship is not a mission
                continue
            vt0 = hand if hand is not None else v["start"] + LEAD_S + AUDIO_LAG_S - info["game_off"]
            saved = _jload(os.path.join(MARKS, f"{rec}_m{i}.json"), {})
            when = (info["game_off"] + t0) if info.get("game_off") is not None else None
            out.append({"rec": rec, "mission": i, "t0": t0, "t1": t1, "minutes": round((t1 - t0) / 60, 1),
                        "map": info["names"][i] if i < len(info["names"]) else "",
                        "when": time.strftime("%Y-%m-%d %H:%M", time.localtime(when)) if when else rec[9:19],
                        "wall": when or 0, "video": v["name"],
                        "covered": round(max(0.0, min(t1, vt0 + v["dur"]) - max(t0, vt0)) / max(1.0, t1 - t0), 2),
                        "marks": len(saved.get("marks") or []), "rough": len(_rough_left(rec, i, saved))})
    return sorted(out, key=lambda m: (m["wall"], m["rec"], m["mission"]), reverse=True)


# ── one mission ─────────────────────────────────────────────────────────────────────────────────────────────
def _crowd(foe, dt):
    """Crowd level 0-3 (nn/goal_check._crowd, selftrain.crowd_curve): enemies within 20 m against their rolling 15 s
    peak (never below 8), 12+ near = full; falls in ~0.5 s, builds over ~4 s."""
    PEAK_S, MIN_PEAK, DOWN, UP = 15.0, 8.0, 1.7, 0.25          # selftrain.CROWD_PEAK_S / CROWD_MIN_PEAK / FOLLOW_*
    n = max(1, int(PEAK_S / dt))
    pk = np.array([max(MIN_PEAK, float(foe[max(0, k - n):k + 1].max())) for k in range(len(foe))])
    tgt = np.maximum(np.clip((foe / pk - 0.3) / 0.2, 0, 1), np.clip((foe - 6) / 6, 0, 1))
    out, v = np.zeros(len(tgt)), float(tgt[0]) if len(tgt) else 0.0
    for k, t in enumerate(tgt):
        v = max(t, v - DOWN * dt) if t < v else min(t, v + UP * dt)
        out[k] = 3.0 * v
    return out


def _game_side(rec: str, a: float, b: float) -> dict:
    """Crowd level every 0.5 s, boss stretches and the game moments (reflex.Moments via nn/tiers.timeline) in [a, b]."""
    foe, boss, on = [], [], None
    for line in open(_rec_path(rec), encoding="utf-8", errors="replace"):
        if '"foe_20"' in line or '"music_combat"' in line:
            try:
                o = json.loads(line)
            except ValueError:
                continue
            t = o.get("t")
            if not isinstance(t, (int, float)) or t < a - 20 or t > b:
                continue
            if o.get("name") == "foe_20":
                foe.append((float(t), float(o.get("value") or 0)))
            elif o.get("group") == "music_combat":
                is_boss = str(o.get("value")).startswith("boss")
                if is_boss and on is None:
                    on = float(t)
                elif not is_boss and on is not None:
                    boss.append([max(a, on), float(t)])
                    on = None
    if on is not None:
        boss.append([max(a, on), b])
    dt = 0.5
    grid = np.arange(a - 20, b + dt, dt)
    if foe:
        ft = np.array([x[0] for x in foe])
        fv = np.array([x[1] for x in foe])
        idx = np.clip(np.searchsorted(ft, grid, side="right") - 1, 0, len(fv) - 1)
        near = np.where(grid >= ft[0], fv[idx], 0.0)
    else:
        near = np.zeros(len(grid))
    crowd = _crowd(near, dt)
    keep = grid >= a
    moments = []
    try:
        from .nn import tiers
        moments = [[round(float(t), 2), str(n), str(r)] for t, n, r in tiers.timeline(rec + ".jsonl") if a <= t <= b]
    except Exception as e:                       # the page still works without them
        moments = []
        print("mark: game moments unavailable:", e, flush=True)
    steps = sorted({round(x[0] % 1.0, 3) for x in foe[:400]})
    return {"t0": round(float(a), 2), "dt": dt, "crowd": [round(float(x), 2) for x in crowd[keep]],
            "near": [int(x) for x in near[keep]], "boss": boss, "moments": moments,
            "clock_step": 10.0 if b >= 10000 else 1.0 if b >= 1000 else 0.1}


def _title(path) -> str:
    return os.path.splitext(os.path.basename(str(path or "")))[0]


def _music_side(off: float, a: float, b: float) -> dict:
    """What Conductor did in [a, b] (recording clock): song changes and in-song jumps (changes.jsonl), hits and how far
    the drums / bass / melody were turned down (the player's action logs)."""
    wa, wb = a + off, b + off
    off = off - AUDIO_LAG_S                       # logged wall -> the game clock at the moment it is heard
    moves, songs = [], []
    rows = _changes_between(wa - 900, wb)
    cur = None
    for r in rows:
        t = float(r.get("heard_wall") or r["wall"]) - off
        b_title, a_title = r.get("b") or "", r.get("a") or ""
        if t < a:
            cur = b_title or cur
            continue
        if not songs:
            songs.append([round(a, 2), cur or a_title or ""])
        same = bool(a_title) and a_title == b_title
        if b_title and not same:
            songs.append([round(t, 2), b_title])
        reason = str(r.get("reason") or "")
        moves.append({"t": round(t, 2), "kind": "jump" if same else "song",
                      "label": (f"jump to {float(r.get('t_in') or 0):.0f}s" if same else b_title or "song change"),
                      "detail": {"from": a_title, "from_s": r.get("a_pos"), "to": b_title, "to_s": r.get("t_in"),
                                 "why": reason, "blend": str(r.get("style") or ""), "decided": round(float(r["wall"]) - off, 2)}})
    if not songs and cur:
        songs.append([round(a, 2), cur])
    parts = []
    lv = {"melody": 1.0, "layer": 1.0, "drums": 1.0}
    low = {"drums": False, "bass": False, "melody": False}
    for stamp, w0, w1 in _sessions():
        if w1 < wa or w0 > wb:
            continue
        for x in _actions(stamp):
            op, w = x.get("op"), float(x.get("wall") or 0)
            if op in lv:
                lv[op] = float(x.get("level", 1.0))
                if w < wa or w > wb:
                    continue
                t1 = w + float(x.get("seconds") or 0) - off
                eff = {"drums": lv["layer"] * lv["drums"], "bass": lv["layer"], "melody": lv["melody"]}
                parts.append([round(t1, 2), round(eff["drums"], 2), round(eff["bass"], 2), round(eff["melody"], 2)])
                for k, v in eff.items():
                    if v <= 0.5 and not low[k]:
                        low[k] = True
                        moves.append({"t": round(w - off, 2), "kind": "part",
                                      "label": f"{k} {'taken out' if v <= 0.15 else 'turned down'}",
                                      "detail": {"level": round(v, 2), "over_s": x.get("seconds")}})
                    elif v >= 0.8:
                        low[k] = False
            elif op in ("accent", "stinger") and wa <= w <= wb:
                shots = x.get("shots") or []
                if op == "accent" and not shots:
                    continue
                if op == "accent":
                    w_hit = w + (float(shots[0][1]) - float(x.get("f") or 0)) / SR
                    nm = re.sub(r"^[0-9a-f]+_", "", _title(shots[0][0]))
                    nm = re.sub(r"\d+$", "", nm).replace("_", " ").strip() or "hit"
                else:
                    w_hit, nm = w, "stinger"
                moves.append({"t": round(w_hit - off, 2), "kind": "hit", "label": nm,
                              "detail": {"decided": round(w - off, 2), "pieces": len(shots)}})
    moves.sort(key=lambda m: m["t"])
    for i, m in enumerate(moves):
        m["id"] = f"{m['kind']}@{m['t']:.2f}"
    return {"moves": moves, "songs": songs, "parts": parts}


def mission(rec: str, mission: int) -> dict:
    """Everything the page draws for one mission."""
    info = rec_info(rec)
    if not 0 <= mission < len(info["missions"]):
        raise ValueError("no such mission")
    a, b = info["missions"][mission]
    v, hand = _pick_video(rec, info, mission, videos())
    if v is None:
        raise ValueError("no footage for this mission")
    off = info.get("game_off")
    if off is None and hand is not None:          # hand-aligned footage: the wall clock comes from the footage file
        off = next((x["start"] + LEAD_S + AUDIO_LAG_S - hand for x in videos() if x["name"] == v["name"]), None)
    sync = {"clock_tol": info.get("off_tol"), "clock_files": info.get("off_n")}
    if hand is not None:
        vt0 = hand
        sync.update(how="hand", text="footage lined up by hand (review/ab/videos.json)")
    else:
        fit = music_fit(v)
        lead = fit["lead"] if fit.get("ok") else LEAD_S
        vt0 = v["start"] + lead + AUDIO_LAG_S - off
        if fit.get("ok"):
            sync.update(how="music", lead=lead, peak=fit["peak"], spread=fit.get("spread"), agree=fit.get("agree"),
                        text="footage matched to the logged music: Conductor's moves within about 0.1 s, game events within about 0.5 s")
        else:
            sync.update(how="file", lead=lead, text="footage lined up from file times only (within about 1 s): " + fit.get("why", ""))
    if info.get("off_tol") and info["off_tol"] > 0.3:
        sync["text"] += f"; this recording's clock is only known to +-{info['off_tol']:.1f} s"
    game = _game_side(rec, a, b)
    music = _music_side(off, a, b) if off is not None else {"moves": [], "songs": [], "parts": []}
    saved = _jload(_marks_path(rec, mission), {})
    return {"rec": rec, "mission": mission, "span": [a, b], "map": info["names"][mission] if mission < len(info["names"]) else "",
            "video": v["name"], "video_dur": round(v["dur"], 2), "vt0": round(vt0, 2), "sync": sync, "game": game,
            "music": music, "nudge": float(saved.get("nudge") or 0.0), "marks": saved.get("marks") or [],
            "rough": _rough_left(rec, mission, saved),
            "kinds": list(KINDS), "reasons": list(REASONS)}


def video_path(rec: str, mission: int) -> str:
    info = rec_info(rec)
    if not 0 <= mission < len(info["missions"]):
        raise ValueError("no such mission")
    v, _ = _pick_video(rec, info, mission, videos())
    if v is None:
        raise ValueError("no footage for this mission")
    return v["path"]


# ── marks ───────────────────────────────────────────────────────────────────────────────────────────────────
def save_marks(body: dict) -> dict:
    """Write review/marks/<recording>_m<mission>.json from what the page posted. The page sends each mark's place in the
    footage (video_t); the recording-clock time t is worked out here, so every mark is on the clock the net sees."""
    rec, mi = str(body.get("rec") or ""), int(body.get("mission", -1))
    info = rec_info(rec)
    if not 0 <= mi < len(info["missions"]):
        raise ValueError("no such mission")
    vt0, nudge = float(body["vt0"]), float(body.get("nudge") or 0.0)
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    num = lambda x: round(float(x), 2)
    out = []
    for m in body.get("marks") or []:
        if m.get("rough"):                        # an untouched rough mark is the marker's guess, not the user's
            continue
        kind = str(m.get("kind"))
        if kind not in KINDS:
            continue
        vt = num(m["video_t"])
        row = {"id": str(m.get("id") or f"k{int(time.time() * 1000)}_{len(out)}")[:40], "kind": kind,
               "t": num(vt0 + nudge + vt), "video_t": vt}
        if m.get("video_t_end") is not None:
            ve = max(vt + 0.1, num(m["video_t_end"]))
            row["t_end"], row["video_t_end"] = num(vt0 + nudge + ve), num(ve)
        if kind == "wrong" and isinstance(m.get("move"), dict):
            mv = m["move"]
            row["move"] = {"id": str(mv.get("id"))[:60], "t": num(mv.get("t", row["t"])), "kind": str(mv.get("kind"))[:20],
                           "label": str(mv.get("label"))[:120]}
            if m.get("reason") in REASONS:
                row["reason"] = m["reason"]
        if kind == "hit" and m.get("why") in HIT_WHY:
            row["why"] = m["why"]
        if kind == "drop" and m.get("way") in ("in", "out"):   # 2026-12-19: drop in (into intensity) / drop out (into calm)
            row["way"] = m["way"]
        row["note"] = str(m.get("note") or "")[:500]
        row["created"] = str(m.get("created") or now)[:25]
        row["edited"] = str(m.get("edited") or row["created"])[:25]
        out.append(row)
    out.sort(key=lambda r: r["t"])
    path = _marks_path(rec, mi)
    if os.path.exists(path):                      # one step back, in case a save wipes something by accident
        try:
            os.makedirs(CACHE, exist_ok=True)
            with open(path, "rb") as f, open(os.path.join(CACHE, os.path.basename(path) + ".prev"), "wb") as g:
                g.write(f.read())
        except OSError:
            pass
    _jsave(path, {"recording": rec, "mission": mi, "span": info["missions"][mi], "video": str(body.get("video") or "")[:120],
                  "vt0": num(vt0), "nudge": num(nudge), "sync": str(body.get("sync") or "")[:20], "saved": now, "marks": out,
                  "rough_dismissed": sorted({str(x)[:40] for x in body.get("rough_dismissed") or []})})
    return {"ok": True, "n": len(out), "marks": out}
