"""Everything the Conductor net needs to know about a song, made during song processing (2026-12-12).

Before: the net's per-song data was made once, by hand, for the training library. A new playlist's songs had none of
it, so the net didn't know them and the old director played. ingest.py now runs this after the beat grids.

Per song (new ones only, each one saved as it finishes, so a stopped run carries on where it was):
  cache/hooks/<key>.json       the song's hooks, or the first blend into it has to find them while you play
  cache/nn/song_struct.pkl     sections, roles, bar lines, jump points, build-ups, hooks (gpu_routes)
  cache/nn/song_profiles.pt    timbre + loudness (conductor_net)
  cache/nn/mel/<key>.npy/json  stem spectrograms, what moves are rendered from (seam) - after the two above:
                               gpu_render.key_for knows a song by these, so a half-prepared song is never offered
  cache/nn/song_events.pkl     the event map (song_events); without it the net just sees an empty map for the song
The 24 kHz audio in cache/nn/wav24 (35 MB a song) is for the training teachers only: `conductor.nn.wave prep`.

A song's structure is also made again when its beat grid changed since ("grid" in its entry names the grid it was made
from). Everything else that already exists is left exactly as it is.

  python -m conductor.nn.song_prep <music folder>    what's missing for one playlist (ingest runs this)
  python -m conductor.nn.song_prep --struct          every registered playlist's song structure again, from the grids now
"""
from __future__ import annotations

import contextlib
import json
import os
import pickle
import sys
import time
import zlib

import numpy as np

from .seam import HERE, MEL_DIR, SR, HOP

CACHE = os.path.join(HERE, "cache")
STAMP = os.path.join(CACHE, "nn", "song_prep.stamp")        # written when song data changed: a running app reads it again
LOCK = os.path.join(CACHE, "nn", "song_prep.lock")
MIN_S = 41.0                                                # the net's song table starts at 40 s (conductor_net._meta)
HOOK_PROCS = 3


# ── files shared by every song: add to them, never touch what's there ──────────
def _load(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    if path.endswith(".pt"):
        import torch
        return torch.load(path, weights_only=False, map_location="cpu")
    with open(path, "rb") as fh:
        return pickle.load(fh)


def replace(tmp: str, path: str) -> None:
    """os.replace, waiting out a reader that has the file open (Windows refuses while it does)."""
    for k in range(100):
        try:
            return os.replace(tmp, path)
        except PermissionError:
            if k == 99:
                raise
            time.sleep(0.1)


@contextlib.contextmanager
def _locked():
    """One writer at a time (a playlist being processed next to a --struct run)."""
    os.makedirs(os.path.dirname(LOCK), exist_ok=True)
    while True:
        try:
            os.close(os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except (FileExistsError, PermissionError):
            try:
                if time.time() - os.stat(LOCK).st_mtime > 120:       # its owner died
                    os.remove(LOCK)
            except OSError:
                pass
            time.sleep(0.05)
    try:
        yield
    finally:
        try:
            os.remove(LOCK)
        except OSError:
            pass


def merge(path: str, new: dict) -> dict:
    """The file's dict with `new` put in, written back in one step. -> the merged dict."""
    with _locked():
        cur = _load(path)
        cur.update(new)
        tmp = f"{path}.{os.getpid()}.tmp"
        if path.endswith(".pt"):
            import torch
            torch.save(cur, tmp)
        else:
            with open(tmp, "wb") as fh:
                pickle.dump(cur, fh)
        replace(tmp, path)
    return cur


def stamp():
    """When song data last changed (None: never)."""
    try:
        return os.stat(STAMP).st_mtime_ns
    except OSError:
        return None


def _touch() -> None:
    tmp = f"{STAMP}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(str(time.time()))
    replace(tmp, STAMP)


# ── one song ───────────────────────────────────────────────────────────────────
def grid_tag(key: str) -> str | None:
    """Which beat grid the song has now: its version + a checksum of its beats and bar lines."""
    from .. import beatgrid
    try:
        with open(beatgrid.path_of(key), encoding="utf-8") as fh:
            g = json.load(fh)
        if g.get("version") != beatgrid.VERSION or not beatgrid.ON:
            return None
        return f"{g['version']}:{zlib.crc32(json.dumps([g['beats'], g['bars']]).encode()):08x}"
    except (OSError, ValueError, KeyError):
        return None


def struct_entry(tr, key: str) -> dict:
    from . import gpu_routes as GR
    return dict(GR.song_struct(tr), grid=grid_tag(key))


def _has_mel(key: str) -> bool:
    return all(os.path.exists(os.path.join(MEL_DIR, key + e)) for e in (".npy", ".json"))


def _find_hooks(tr) -> None:
    """In a worker process: the song's hooks (hooks.find caches them)."""
    try:
        from ..train_libs import _low_priority
        _low_priority()
        from .. import hooks
        hooks.find(tr)
    except Exception as e:
        print(f"hooks: {tr.title}: {e!r}"[:200], file=sys.stderr, flush=True)


def _library(folder: str):
    from ..library import Library
    with contextlib.redirect_stdout(sys.stderr):
        return Library.build(folder, CACHE, progress=lambda m: None, backfill=False, cached_only=True)


def _plan(folder: str) -> list[dict]:
    """The folder's songs with something missing, what that is, and why nothing can be made for some ("why")."""
    from ..analysis import cache_key
    from ..library import scan
    from . import conductor_net as CN, gpu_routes as GR, heard as HD, song_events as SE    # HD: songs prepared before 2026-12-21
    S, P, E = _load(GR.STRUCT), _load(CN.PROFILES), _load(SE.OUT)
    jobs, seen = [], set()
    for p in scan(folder):
        k = cache_key(p)
        if k in seen:
            continue
        seen.add(k)
        tag = grid_tag(k)
        j = {"key": k, "path": p, "title": os.path.splitext(os.path.basename(p))[0], "why": None, "new": k not in S,
             "mel": not _has_mel(k), "prof": k not in P, "events": k not in E,
             "struct": k not in S or (tag is not None and S[k].get("grid") != tag) or HD._energy(k, S[k]) is None}
        if not (j["mel"] or j["prof"] or j["struct"] or j["events"]):
            continue
        try:
            with open(os.path.join(CACHE, k + ".json"), encoding="utf-8") as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            d = {}
        if not d.get("ml"):
            j["why"] = "not analysed"
        elif float(d.get("duration") or 0) < MIN_S:
            j["why"] = "too short: the net leaves it out"
        elif j["mel"] and len(d.get("downbeats") or []) < 16:
            j["why"] = "no steady beat: the net leaves it out"
        elif j["mel"] and not os.path.exists(os.path.join(CACHE, "stems", k + "_rhythm.flac")):
            j["why"] = "no stems"
        jobs.append(j)
    return jobs


def _mel_and_profile(key: str, mel, want_mel: bool):
    """-> (magnitudes or None when they exist, their json, profile)."""
    import torch
    from . import conductor_net as CN, seam
    from .gpu import device
    m, info = seam.song_mel(key, mel) if want_mel else (np.load(os.path.join(MEL_DIR, key + ".npy")), None)
    with torch.no_grad():
        pf = CN.song_profile(torch.from_numpy(m).to(device()).float())
    return (m if want_mel else None), info, pf


def prep(folder: str) -> dict:
    """Make whatever the folder's songs are missing. Prints ingest's progress lines."""
    from ..train_libs import _low_priority
    _low_priority()
    jobs = _plan(folder)
    if not jobs:
        return {"songs": 0, "failed": 0}
    from .gpu import live
    live()                                                  # (song processing is for playing: the processor may do it)
    import torch                                            # 2026-12-20: on the graphics card, else the processor (gpu.device):
                                                            # the net can play on the processor too (net_director)
    n, k, made, failed, changed = len(jobs), 0, 0, 0, False
    for j in jobs:
        if j["why"]:
            k, failed = k + 1, failed + 1
            print(f"[{k}/{n}] FAIL {j['title'][:60]}: {j['why']}", flush=True)
    todo = [j for j in jobs if j["why"] is None]
    if not todo:
        return {"songs": 0, "failed": failed}
    from .. import hooks
    from ..analysis import cache_key
    from . import conductor_net as CN, gpu_routes as GR, seam, song_events as SE
    from .gpu import job
    with job("song prep", need_mb=1500):
        undrummed = [j["path"] for j in todo
                     if j["mel"] and not os.path.exists(os.path.join(CACHE, "stems", j["key"] + "_drums.flac"))]
        if undrummed:                                       # split before the drums were kept on their own (2026-11-24)
            try:
                from ..stems_pass import backfill_drums
                with contextlib.redirect_stdout(sys.stderr):
                    backfill_drums(undrummed)
            except Exception as e:
                print(f"drum stems: {e!r}"[:200], file=sys.stderr, flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        tracks = {cache_key(t.path): t for t in _library(folder).tracks} if any(j["struct"] for j in todo) else {}
        find = [j["key"] for j in todo if j["new"] and j["key"] in tracks
                and not os.path.exists(os.path.join(hooks.CACHE, j["key"] + ".json"))]
        pool, wait = None, {}
        if find:
            from .. import jitcache
            pool = jitcache.pool(min(HOOK_PROCS, len(find)))
            wait = {key: pool.submit(_find_hooks, tracks[key]) for key in find}
        mel, ev = seam._melspec(), {}
        os.makedirs(MEL_DIR, exist_ok=True)
        try:
            for j in todo:
                k += 1
                t0, key = time.time(), j["key"]
                try:
                    st = m = info = pf = None
                    if j["struct"]:
                        if key not in tracks:
                            raise ValueError("not in the library")
                        if key in wait:
                            try:
                                wait[key].result(timeout=600)
                            except Exception as e:          # no hooks: the net's blends do without
                                print(f"hooks: {j['title']}: {e!r}"[:200], file=sys.stderr, flush=True)
                        st = struct_entry(tracks[key], key)
                    if j["mel"] or j["prof"]:
                        m, info, pf = _mel_and_profile(key, mel, j["mel"])
                    if st is not None:
                        merge(GR.STRUCT, {key: st})
                    if j["prof"]:
                        merge(CN.PROFILES, {key: pf})
                    if m is not None:
                        seam.save_mel(key, m, info)
                    changed = True
                    if j["events"]:
                        GR.forget()
                        ev.update(SE.run([key]))
                    made += 1
                    print(f"[{k}/{n}] {time.time() - t0:4.1f}s {j['title'][:60]}", flush=True)
                except Exception as e:
                    failed += 1
                    print(f"[{k}/{n}] FAIL {j['title'][:60]}: {e!r}"[:200], flush=True)
                if len(ev) >= 50:                           # a 50 MB file here: in batches
                    merge(SE.OUT, ev)
                    ev = {}
        finally:
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
            if ev:
                merge(SE.OUT, ev)
            if changed:
                _touch()
    return {"songs": made, "failed": failed}


def renew(key: str) -> None:
    """A song was split again (splitter.redo): its spectrograms, profile and event map from the new split. A running app
    keeps what it has read of the song until its next start (the length and the beats are the same)."""
    from . import conductor_net as CN, gpu_routes as GR, seam, song_events as SE
    if not _has_mel(key):                                   # the net doesn't know this song: nothing to renew
        return
    with open(os.path.join(MEL_DIR, key + ".json"), encoding="utf-8") as fh:
        added = json.load(fh).get("added")
    m, info, pf = _mel_and_profile(key, seam._melspec(), True)
    if not added:
        info.pop("added", None)
    seam.save_mel(key, m, info)
    merge(CN.PROFILES, {key: pf})
    if key in GR.struct():
        merge(SE.OUT, SE.run([key]))


# ── every song's structure from the grids there are now ────────────────────────
def all_structs(known, progress=lambda k, n, s, title: None) -> dict:
    """{key: structure} for the known songs of every registered playlist (the first playlist with the song counts:
    loudness ranks are the playlist's)."""
    from ..analysis import cache_key
    from ..playlists import all_playlists
    out = {}
    for folder in all_playlists().values():
        if not os.path.isdir(folder):
            continue
        for t in _library(folder).tracks:
            k = cache_key(t.path)
            if k not in known or k in out:
                continue
            t0 = time.time()
            out[k] = struct_entry(t, k)
            progress(len(out), len(known), time.time() - t0, t.title)
    return out


def rebuild_structs() -> dict:
    from . import gpu_routes as GR
    known = set()
    for p in os.listdir(MEL_DIR):
        if p.endswith(".json"):
            with open(os.path.join(MEL_DIR, p), encoding="utf-8") as fh:
                if json.load(fh).get("frames", 0) * HOP / SR > 40:      # as conductor_net._meta
                    known.add(p[:-5])
    old = _load(GR.STRUCT)
    new = all_structs(known, lambda k, n, s, title: print(f"[{k}/{n}] {s:4.1f}s {title[:60]}", flush=True))
    if new:
        merge(GR.STRUCT, new)
        _touch()
    moved = sum(k not in old or len(old[k]["db"]) != len(v["db"]) or not np.allclose(old[k]["db"], v["db"], atol=0.005)
                for k, v in new.items())
    return {"rebuilt": len(new), "bar lines moved": moved,
            "no beat grid (old tempo map)": sorted(v["title"] for v in new.values() if v["grid"] is None),
            "left as they were (in no playlist now)": len(set(old) - set(new)),
            "with builds": sum(bool(v["build_into"]) for v in new.values()),
            "with hooks": sum(bool(v["hooks"]) for v in new.values())}


if __name__ == "__main__":
    for s_ in (sys.stdout, sys.stderr):
        s_.reconfigure(encoding="utf-8", errors="replace")
    av = sys.argv[1:]
    if av == ["--struct"]:
        print(json.dumps(rebuild_structs(), indent=1, ensure_ascii=False))
    elif len(av) == 1 and not av[0].startswith("-"):
        prep(av[0])
    else:
        raise SystemExit(__doc__)
