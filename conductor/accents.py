"""Parts of a song, ready to be laid over it when something happens in the game (2026-12-13).

User: "cutting up parts of the song that we can overlay on top ... if we have a big hit in the song, if you get picked up
by an enemy, or all of a sudden there's a big crowd, or you go down, we play the big hit sound."

stems_pass already marked where every song has its impacts, fills and risers. This cuts them again from the stems and
makes them usable on their own, all from the song itself (so always in key) and never with vocals:

  hit    drums + bass, the attack exactly on the beat, dying away within a second (no second groove on top)
  big    the same hit, longer, with a hall behind it
  fill   drums, the last half bar, ends on the beat it leads into
  riser  everything but drums / bass / vocals, swelling up to 8 s into a beat; played from any point to fit the time left

Cut once per song on first use: cache/accents/<key>_*.wav + <key>.json. Every part comes out at a fixed loudness.
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import pathmap

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEMS = os.path.join(HERE, "cache", "stems")
OUT = os.path.join(HERE, "cache", "accents")
SR = 44100
VERSION = 4
PRE = 0.080                        # s of the part before its beat: it fades in, it doesn't just start
LOUD_DB = -11.0                    # the songs' loud parts (players.LEVEL_TARGET_DB)
LEVEL = {"hit": 2.5, "big": 5.0, "fill": 0.0, "riser": -1.5}     # dB against that, at the part's loudest
MAX_GAIN = 12.0                    # a hit that needs more than this was never a big one
_HALL = None


def _rms_db(x) -> float:
    return float(10 * np.log10((x ** 2).mean() + 1e-12))


def _hall():
    """2.2 s of decaying, darkening stereo noise: the room behind the big hits."""
    global _HALL
    if _HALL is None:
        rng = np.random.default_rng(7)
        t = np.arange(int(2.2 * SR)) / SR
        n = rng.standard_normal((len(t), 2)).astype(np.float32)
        f = np.fft.rfftfreq(len(n), 1 / SR)[:, None]             # 180 Hz - 5.2 kHz
        n = np.fft.irfft(np.fft.rfft(n, axis=0) / np.sqrt((1 + (180 / np.maximum(f, 1)) ** 4) * (1 + (f / 5200) ** 4)), len(n), axis=0)
        n = n * np.exp(-t / 0.42)[:, None] * np.clip(t / 0.012, 0, 1)[:, None]
        _HALL = (n / np.sqrt((n ** 2).sum(0))).astype(np.float32)
    return _HALL


def _read(path, a, b):
    import soundfile as sf
    with sf.SoundFile(path) as f:
        a = max(0, int(a))
        f.seek(min(a, len(f)))
        y = f.read(max(0, int(b) - a), dtype="float32", always_2d=True)
    return y if y.shape[1] == 2 else np.repeat(y[:, :1], 2, axis=1)


STEP = 88                          # 2 ms


def flux(y) -> np.ndarray:
    """How hard the sound strikes, every 2 ms. The highs are lifted: a stick or a beater is sharp, its boom comes later."""
    x = np.diff(y.mean(1), prepend=0.0)
    n = len(x) // STEP
    e = np.sqrt((x[:n * STEP].reshape(-1, STEP) ** 2).mean(1))
    e = np.convolve(e, (.25, .5, .25), "same")
    return np.maximum(0.0, np.diff(e, prepend=e[:1]))


def strike(y, around: int, reach: float) -> int | None:
    """The sample where the hardest strike within +-reach s of `around` starts; None when nothing stands out there."""
    f, c, r = flux(y), around // STEP, int(reach * SR / STEP)
    lo, hi = max(1, c - r), min(len(f), c + r + 1)
    if hi - lo < 3:
        return None
    k = lo + int(np.argmax(f[lo:hi]))
    if f[k] < 4.0 * np.median(f) + 1e-5:
        return None
    while k > lo and f[k - 1] > 0.25 * f[k] and f[k - 1] < f[k]:      # back to where it starts to rise
        k -= 1
    return k * STEP


def _hits(key, marks):
    out, p = [], os.path.join(STEMS, key + "_rhythm.flac")
    if not os.path.exists(p):
        return out
    for c in marks:
        t = float(c["t"])
        if t < 0.2:
            continue
        a0 = int((t - 0.12) * SR)
        near = _read(p, a0, (t + 0.18) * SR)
        k = strike(near, int(0.12 * SR), 0.07) if len(near) >= 0.25 * SR else None
        if k is None:
            continue
        a = a0 + k
        y = _read(p, a - int(PRE * SR), a + int(1.2 * SR))
        if len(y) < 0.8 * SR:
            continue
        lvl = _rms_db(y[int(PRE * SR):int((PRE + 0.2) * SR)])
        # the next drum after it: one hit is wanted, not a scrap of the groove. The room carries it from there.
        f, i0 = flux(y), int(PRE * SR / STEP)
        main, rest = f[max(0, i0 - 3):i0 + 12].max() + 1e-9, f[i0 + 25:i0 + 300]
        again = np.where(rest > 0.3 * main)[0]
        clean = (int(again[0]) + 25) * STEP / SR if len(again) else 0.6
        out.append((y, lvl, float(c.get("score", 0)) + 20 * min(clean, 0.5), clean))
    if not out:
        return out
    top = max(o[1] for o in out)                            # the loudest ones of the song, best first
    return sorted([o for o in out if o[1] >= top - 8 and LOUD_DB - o[1] < MAX_GAIN], key=lambda o: -(o[1] + 0.3 * o[2]))


def _shape(y, hold, tau):
    t = np.arange(len(y)) / SR - PRE
    g = np.where(t < hold, 1.0, np.exp(-(t - hold) / tau))
    g *= np.where(t < -0.002, 0.5 - 0.5 * np.cos(np.pi * np.clip((t + PRE) / (PRE - 0.002), 0, 1)), 1.0) ** 1.5
    g[-2205:] *= np.linspace(1, 0, 2205)
    return (y * g[:, None]).astype(np.float32)


def _to(y, kind, ref) -> np.ndarray:
    y = y * 10 ** ((LOUD_DB + LEVEL[kind] - _rms_db(ref)) / 20)
    return (0.95 * np.tanh(y / 0.95)).astype(np.float32)    # peaks rounded off, not the whole hit turned down


def build(path: str) -> dict:
    """Cut this song's parts (about a second); {} when it has nothing to cut from."""
    import soundfile as sf
    from .analysis import cache_key
    key = cache_key(path)
    try:
        marks = json.load(open(os.path.join(STEMS, key + "_callouts.json"), encoding="utf-8"))["callouts"]
    except (OSError, ValueError, KeyError):
        return {}
    os.makedirs(OUT, exist_ok=True)
    parts = {"hit": [], "big": [], "fill": [], "riser": []}

    def put(kind, y, lead, n):
        f = f"{key}_{kind}{n}.wav"
        sf.write(os.path.join(OUT, f), y, SR, subtype="PCM_16")
        parts[kind].append({"file": f, "lead": round(lead, 4), "len": round(len(y) / SR, 3)})
    for n, (y, lvl, _, clean) in enumerate(_hits(key, [c for c in marks if c["type"] == "impact"])):
        ref = slice(int(PRE * SR), int((PRE + 0.2) * SR))
        s = _shape(y, *((0.16, 0.16) if clean > 0.4 else (max(0.04, clean - 0.05), 0.03)))
        put("hit", _to(s, "hit", s[ref]), PRE, n)
        s = _shape(y, *((0.3, 0.3) if clean > 0.5 else (max(0.04, clean - 0.05), 0.04)))
        m = len(s) + len(_hall()) - 1                           # plain numpy: nothing heavy to import mid-mission
        wet = np.fft.irfft(np.fft.rfft(s, 1 << 18, axis=0) * np.fft.rfft(_hall(), 1 << 18, axis=0), 1 << 18, axis=0)[:m]
        wet *= 10 ** ((_rms_db(s[ref]) - 8.0 - _rms_db(wet[ref.stop:ref.stop + SR // 2])) / 20)
        b = wet
        b[:len(s)] += s
        b[-SR // 2:] *= np.linspace(1, 0, SR // 2)[:, None] ** 2
        put("big", _to(b.astype(np.float32), "big", b[ref]), PRE, n)
    drums = os.path.join(STEMS, key + "_drums.flac")
    for n, c in enumerate([c for c in marks if c["type"] == "fill"]):
        if not os.path.exists(drums):
            break
        L = float(c["end"]) - float(c["t"])
        y = _read(drums, float(c["t"]) * SR, float(c["end"]) * SR)
        if len(y) < 0.3 * SR or _rms_db(y) < -38:
            continue
        y[:882] *= np.linspace(0, 1, 882)[:, None] ** 1.5
        y[-220:] *= np.linspace(1, 0, 220)[:, None]
        put("fill", _to(y, "fill", y), L, n)
    for n, c in enumerate([c for c in marks if c["type"] == "riser"]):
        src = os.path.join(STEMS, f"{key}_riser_{int(float(c['t']) * 1000)}.wav")
        if not os.path.exists(src):
            src = pathmap.local(c.get("file") or "")
        if not os.path.exists(src):
            continue
        y = _read(src, 0, 60 * SR)
        f = min(len(y), int(0.25 * SR))                        # the cutter faded its last 0.25 s: undo that
        y[-f:] /= np.maximum(np.linspace(1, 0, f) ** 2, 0.06)[:, None]
        y[-882:] *= np.linspace(1, 0, 882)[:, None]
        if len(y) < 1.5 * SR or _rms_db(y[-SR // 2:]) < -40:
            continue
        x = np.linspace(0, 1, len(y))
        y = (y * (0.3 + 0.7 * x ** 1.5)[:, None]).astype(np.float32)
        put("riser", _to(y, "riser", y[-SR // 2:]), len(y) / SR, n)
    json.dump({"version": VERSION, "parts": parts}, open(os.path.join(OUT, key + ".json"), "w", encoding="utf-8"), indent=1)
    return parts


def load(path: str) -> dict:
    """{"hit": [{file, lead, len}], "big": [...], "fill": [...], "riser": [...]}, files with their full path."""
    from .analysis import cache_key
    parts = None
    try:
        d = json.load(open(os.path.join(OUT, cache_key(path) + ".json"), encoding="utf-8"))
        if d.get("version") == VERSION:
            parts = d["parts"]
    except (OSError, ValueError, KeyError):
        pass
    if parts is None:
        parts = build(path)
    return {k: [dict(p, file=os.path.join(OUT, p["file"])) for p in v] for k, v in parts.items()}


# ── crashes (2026-12-17) ────────────────────────────────────────────────────────────────────────────────────
# User: "hits need to have more of a blend in. They can't just be like a snare drum or a bass drum kick. They need to be
# like a big crash in a song. Usually it's associated with drops." A crash is the whole song (not drums + bass alone) at
# the bar where it comes in hardest, with the beat before it swelling in and a long ring after it. Its own files
# (<key>_crash<n>.wav + <key>.crash.json), so the hits cut above stay as they are. Only cut and used with
# CONDUCTOR_CRASH_HITS=1 (training and the marking page; the game keeps its hits until a net is trained with them).
def crash_on() -> bool:
    return os.environ.get("CONDUCTOR_CRASH_HITS", "0") == "1"


CRASH_HZ = 10                      # the level curves of ml_pass
CRASH_VERSION = 2                  # 2: also cut as full / drums+bass / drums (2026-12-18), mixed like the song
CRASH_LEVEL = 3.0                  # dB against LOUD_DB at the landing
CRASH_RING = 2.6                   # s after the landing


def _crash_spots(path: str, n: int = 6) -> list:
    """[(song time, score, seconds of one beat)] of the bars where the song comes in hardest without singing, best first."""
    from .ml_pass import ml_path
    try:
        d = json.load(open(ml_path(path), encoding="utf-8"))
        st = {k: np.asarray(v, float) for k, v in d["stems_db"].items()}
        db, beats = [float(x) for x in d.get("downbeats") or []], [float(x) for x in d.get("beats") or []]
    except (OSError, ValueError, KeyError):
        return []
    if len(db) < 8 or len(beats) < 16 or "vocals" not in st:
        return []
    pw = lambda x: 10 ** (x / 10)
    band = sum(pw(v) for k, v in st.items() if k != "vocals") + 1e-12
    lvl, vox = 10 * np.log10(band), (st["vocals"] > 10 * np.log10(band + pw(st["vocals"])) - 6) & (st["vocals"] > -50)
    drums = st.get("drums", lvl)
    top, beat = float(np.percentile(lvl, 90)), float(np.median(np.diff(beats)))
    w, out = int(1.5 * CRASH_HZ), []
    for t in db:
        i = int(round(t * CRASH_HZ))
        if i < 2 * w or i + 4 * CRASH_HZ >= len(lvl):
            continue
        after, before = float(lvl[i:i + w].mean()), float(lvl[i - w:i].mean())
        if after < top - 3.0 or vox[i - CRASH_HZ:i + 3 * CRASH_HZ].mean() > 0.1:
            continue                                            # a quiet bar, or someone is singing over it
        jump = float(np.clip(after - before, 0.0, 12.0))        # it comes IN here: a drop landing, not just a loud bar
        kick = float(np.clip(drums[i:i + 5].max() - drums[i - w:i].mean(), 0.0, 12.0))
        out.append((t, 1.0 * jump + 0.5 * kick + (after - top), beat))
    out.sort(key=lambda o: -o[1])
    keep = []
    for o in out:                                               # not the same landing twice (a repeated chorus is fine)
        if all(abs(o[0] - k[0]) > 8.0 for k in keep):
            keep.append(o)
    return keep[:n]


def _cymbal_db(key: str, t: float) -> float:
    """How much of the drums' sound in the second after t is up high (a crash cymbal rings there; a kick doesn't)."""
    y = _read(os.path.join(STEMS, key + "_drums.flac"), (t + 0.05) * SR, (t + 0.9) * SR)
    if len(y) < 0.5 * SR:
        return -60.0
    sp = np.abs(np.fft.rfft(y.mean(1) * np.hanning(len(y)))) ** 2
    f = np.fft.rfftfreq(len(y), 1 / SR)
    return float(10 * np.log10(sp[f >= 6000].sum() / (sp.sum() + 1e-12) + 1e-9))


def build_crashes(path: str, want: int = 2) -> list:
    import soundfile as sf
    from .analysis import cache_key
    key = cache_key(path)
    os.makedirs(OUT, exist_ok=True)
    spots = _crash_spots(path)
    parts = []
    dr = os.path.join(STEMS, key + "_drums.flac")
    if spots and os.path.exists(dr):
        spots = sorted(((t, s + 0.4 * float(np.clip(_cymbal_db(key, t) + 30.0, 0.0, 20.0)), b) for t, s, b in spots), key=lambda o: -o[1])
    rh = os.path.join(STEMS, key + "_rhythm.flac")
    if spots:
        from . import routes
        data = routes.decoded(path)
        sgain = float(routes._GAIN.get(path, 1.0))          # the stems at the decoded song's level (players._stem_level)
        for t, score, beat in spots[:want]:
            lead = float(np.clip(beat, 0.3, 0.7))               # the beat before it: the blend in
            a = int(t * SR)
            if os.path.exists(dr):                              # onto the drum that lands it, not the grid's guess
                near = _read(dr, a - int(0.12 * SR), a + int(0.18 * SR))
                k = strike(near, int(0.12 * SR), 0.07) if len(near) >= 0.25 * SR else None
                if k is not None:
                    a += k - int(0.12 * SR)
            i0, i1 = a - int(lead * SR), a + int(CRASH_RING * SR)
            if i0 < 0 or i1 > len(data):
                continue
            x = np.arange(i1 - i0) / SR - lead
            g = np.where(x < 0, 0.75 * np.clip(1 + x / lead, 0, 1) ** 2, 1.0)        # swells in, then lands at full
            g = np.where(x > 0.5, np.exp(-(x - 0.5) / 0.85), g)
            ref = slice(int(lead * SR), int((lead + 0.3) * SR))
            m = len(x) + len(_hall()) - 1                       # a room behind it, as the big hits have
            H = np.fft.rfft(_hall(), 1 << 19, axis=0)
            k_wet = None

            def shape(y):                                       # every piece the same way, so they add up as the song does
                nonlocal k_wet
                y = y * g[:, None].astype(np.float32)
                y[-SR // 2:] *= (np.linspace(1, 0, SR // 2) ** 2)[:, None].astype(np.float32)
                wet = np.fft.irfft(np.fft.rfft(y, 1 << 19, axis=0) * H, 1 << 19, axis=0)[:m]
                if k_wet is None:
                    k_wet = 10 ** ((_rms_db(y[ref]) - 10.0 - _rms_db(wet[ref.stop:ref.stop + SR // 2])) / 20)
                wet = wet * k_wet
                wet[:len(y)] += y
                wet[-SR // 2:] *= (np.linspace(1, 0, SR // 2) ** 2)[:, None]
                return wet
            full = shape(np.array(data[i0:i1], np.float32))
            k_out = 10 ** ((LOUD_DB + CRASH_LEVEL - _rms_db(full[ref])) / 20)
            out = (0.95 * np.tanh(full * k_out / 0.95)).astype(np.float32)
            f = f"{key}_crash{len(parts)}.wav"
            sf.write(os.path.join(OUT, f), out, SR, subtype="PCM_16")
            row = {"file": f, "lead": round(lead, 4), "len": round(len(out) / SR, 3), "t": round(a / SR, 3), "score": round(score, 2)}
            if os.path.exists(rh) and os.path.exists(dr):       # the pieces: full, drums + bass, drums (before the soft clip)
                pieces = {"f": full, "r": shape(_read(rh, i0, i1) * sgain), "d": shape(_read(dr, i0, i1) * sgain)}
                if all(len(v) == len(full) for v in pieces.values()):
                    for nm, v in pieces.items():
                        sf.write(os.path.join(OUT, f[:-4] + "_" + nm + ".wav"), (v * k_out).astype(np.float32), SR, subtype="FLOAT")
                    row["pieces"] = True
            parts.append(row)
    json.dump({"version": CRASH_VERSION, "parts": parts}, open(os.path.join(OUT, key + ".crash.json"), "w", encoding="utf-8"), indent=1)
    return parts


def crashes(path: str) -> list:
    """[{file, lead, len, t (song time it lands on), score}] best first; cut on first use. [] = the song has none."""
    from .analysis import cache_key
    parts = None
    try:
        d = json.load(open(os.path.join(OUT, cache_key(path) + ".crash.json"), encoding="utf-8"))
        if d.get("version") == CRASH_VERSION:
            parts = d["parts"]
    except (OSError, ValueError, KeyError):
        pass
    if parts is None:
        parts = build_crashes(path)
    return [dict(p, file=os.path.join(OUT, p["file"])) for p in parts]


if __name__ == "__main__":                                     # python -m conductor.accents <folder>: cut them all now
    import sys
    from .library import scan
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for p_ in scan(sys.argv[1]):
        b_ = load(p_)
        print(os.path.basename(p_)[:50], {k: len(v) for k, v in b_.items()}, flush=True)
