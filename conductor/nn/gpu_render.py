"""GPU renderer for the self-training loop (2026-12-08).

User: "I want to leverage the GPU as much as possible ... The CPU is slow". The judge only needs what a move
SOUNDS like per 0.4 s tick (loudness, low / mid / high energy, flux), not the audio itself. So candidate moves are
composed on the GPU straight from the stem spectrograms already made for SeamNet (cache/nn/mel: drums, bass,
everything else, per song): every segment of song, every stem gain curve, every crossfade becomes a gain on a
spectrogram, summed in the power domain - thousands of candidates per second, batched.

Kept honest the same way the session rebuild is: `validate` rebuilds rated options from their logged actions and
compares tick by tick with the features of the clips you actually heard (calibration fitted on half the moments,
error reported on the other half).

  python -m conductor.nn.gpu_render validate    -> cache/nn/gpu_render_check.json
  python -m conductor.nn.gpu_render bench       candidates per second
"""
from __future__ import annotations

import json
import os
import random
import sys
import time

import numpy as np

from .seam import HERE, MEL_DIR, SR, HOP, N_MELS

FPS = SR / HOP                       # spectrogram frames per second (~43)
TICK = 0.4
_SONGS: dict = {}
_KEYS: dict = {}
_READ: dict = {"mtime": None, "files": set()}


def _titles() -> dict:
    """{title: key}. Read again when songs were added (a playlist processed while the app runs)."""
    try:
        t = os.stat(MEL_DIR).st_mtime_ns
    except OSError:                                # fresh install: no song processed yet
        return _KEYS
    if t != _READ["mtime"]:
        _READ["mtime"], late = t, []
        for p in sorted(os.listdir(MEL_DIR)):              # (Linux lists in no order; of two songs with one title the last counts)
            if p.endswith(".json") and p not in _READ["files"]:
                with open(os.path.join(MEL_DIR, p), encoding="utf-8") as fh:
                    m = json.load(fh)
                _READ["files"].add(p)
                if m.get("added"):
                    late.append(m)
                else:
                    _KEYS[m.get("title")] = m["key"]
        for m in late:                             # a later copy never takes over a title the library already had
            _KEYS.setdefault(m.get("title"), m["key"])
    return _KEYS


def key_for(title_or_path: str) -> str | None:
    """Song title or path -> cache key of its spectrograms."""
    keys = _titles()
    if title_or_path in keys:
        return keys[title_or_path]
    try:
        from ..analysis import cache_key
        k = cache_key(title_or_path)
        return k if all(os.path.exists(os.path.join(MEL_DIR, k + e)) for e in (".npy", ".json")) else None
    except Exception:
        return None


def song(key: str):
    """(3, 80, T) magnitude spectrogram on the live device (gpu.device()), fp16, cached."""
    import torch
    if key in _SONGS:
        _SONGS[key] = _SONGS.pop(key)             # most recently used goes last
    else:
        while len(_SONGS) >= MAX_SONGS:           # keep VRAM bounded (~5 MB a song); oldest out first
            _SONGS.pop(next(iter(_SONGS)))
        _SONGS[key] = torch.from_numpy(np.load(os.path.join(MEL_DIR, key + ".npy"))).to(_gpu.device())
    return _SONGS[key]


MAX_SONGS = 400


def _bands():
    import torchaudio
    import torch
    fb = torchaudio.functional.melscale_fbanks(1025, 0.0, SR / 2, N_MELS, SR)     # (freq, mel)
    f = torch.linspace(0, SR / 2, 1025)
    centre = (fb * f[:, None]).sum(0) / fb.sum(0).clamp_min(1e-9)
    return [(centre >= lo) & (centre < hi) for lo, hi in ((20, 200), (200, 2000), (2000, 10000))]


_B = None
_C = None


def _centres():
    """Centre frequency (Hz) of each mel bin, on the GPU (for band splits)."""
    global _C
    if _C is None:
        import torch
        import torchaudio
        fb = torchaudio.functional.melscale_fbanks(1025, 0.0, SR / 2, N_MELS, SR)
        f = torch.linspace(0, SR / 2, 1025)
        _C = ((fb * f[:, None]).sum(0) / fb.sum(0).clamp_min(1e-9)).to(_gpu.device())
    return _C


from . import gpu as _gpu
_gpu.register(sys.modules[__name__], "_SONGS")
_gpu.register(sys.modules[__name__], "_B")
_gpu.register(sys.modules[__name__], "_C")


def hold_gain(E, fps: float, spans):
    """routes._hold_gain on the GPU (2026-12-09): make-up gain over each blend so it neither dips under the music
    before it nor jumps over the music after it. E (B, F) power above 120 Hz per frame; spans [(t0, t1) | None].
    Returns (B, F) AMPLITUDE gain (1 outside the spans)."""
    import torch
    import torch.nn.functional as Fn
    B, F = E.shape
    g = torch.ones(B, F, device=E.device)
    hop = max(1, int(round(0.05 * fps)))
    for b, sp in enumerate(spans):
        if not sp:
            continue
        f0, f1 = int(sp[0] * fps), min(F, int(sp[1] * fps))
        if f1 - f0 < int(0.5 * fps):
            continue
        r0 = max(0, f0 - int(1.5 * fps))
        level = E[b, r0:f0].mean().sqrt() + 1e-9
        a1 = min(F, f1 + int(1.5 * fps))
        after = E[b, f1:a1].mean().sqrt() + 1e-9 if a1 - f1 >= int(0.25 * fps) else level
        e = E[b, f0:f1]
        env = Fn.avg_pool1d(e[None, None], 4 * hop, stride=1, padding=2 * hop, count_include_pad=False)[0, 0, :e.shape[0]].sqrt() + 1e-9
        line = level + (after - level) * torch.linspace(0, 1, e.shape[0], device=E.device)
        lo, hi = line * 10 ** (-1.5 / 20), line * 10 ** (1.5 / 20)
        gg = torch.where(env < lo, lo / env, torch.where(env > hi, hi / env, torch.ones_like(env)))
        gg = gg.clamp(10 ** (-9 / 20), 10 ** (6 / 20))
        k = 8 * hop                                                       # ~400 ms smoothing, no pumping
        gg = Fn.avg_pool1d(Fn.pad(gg[None, None], (k, k), mode="replicate"), 2 * k + 1, stride=1)[0, 0]
        g[b, f0:f1] = gg[:f1 - f0]
    return g


STEMS = ("drums", "bass", "top")
KNOBS = ("eqlo", "eqhi")             # a segment's low / high knob, lines in "gains" like the parts (routes.EQ_HZ: 200 | 2000 Hz)


def _interp(t, xs, ys):
    """Batched piecewise-linear interpolation on the GPU. t (F,), xs/ys (..., K) sorted -> (..., F)."""
    import torch
    tt = t.expand(*xs.shape[:-1], t.shape[0]).contiguous()
    j = torch.searchsorted(xs.contiguous(), tt).clamp(1, xs.shape[-1] - 1)
    x0, x1 = xs.gather(-1, j - 1), xs.gather(-1, j)
    y0, y1 = ys.gather(-1, j - 1), ys.gather(-1, j)
    w = ((tt - x0) / (x1 - x0).clamp_min(1e-6)).clamp(0, 1)
    return y0 + (y1 - y0) * w


def render_batch(cands: list[list[dict]], dur: float, chunk: int = 128):
    """Power spectrograms (B, F, 80) of many timelines at once - one set of tensor ops per chunk, no per-candidate
    Python in the maths. Segment fields as in `render`."""
    import torch
    keys = sorted({s["key"] for c in cands for s in c})
    bank = torch.cat([song(k) for k in keys], -1).permute(2, 0, 1).contiguous()   # (Tsum, 3, 80) fp16
    lens = [song(k).shape[-1] for k in keys]
    offs = dict(zip(keys, np.cumsum([0] + lens[:-1]).tolist()))
    lens = dict(zip(keys, lens))
    F = int(dur * FPS) + 1
    dev = bank.device
    t = torch.arange(F, device=dev, dtype=torch.float32) / FPS
    K = max([2] + [len(p) for c in cands for s in c for p in (s.get("gains") or {}).values()])
    outs = []
    # 2026-12-10 night: chunks are sized by their OWN segment count (B x S <= chunk x 4). One long generated plan
    # used to pad all 128 candidates of every chunk to its length, overflowing VRAM into shared memory (2 stalls).
    c0 = 0
    while c0 < len(cands):
        B = chunk
        while B > 1 and B * max(len(c) for c in cands[c0:c0 + B]) > chunk * 4:
            B //= 2
        part = cands[c0:c0 + B]
        c0 += len(part)
        B = len(part)
        S = max(len(c) for c in part)
        num = np.zeros((B, S, 8), np.float32)              # off, T, at, t0, t1, rate, fade_in, fade_out
        band = np.zeros((B, S, 2), np.float32)             # 2026-12-09: kept frequencies (lo, hi Hz); 0 = all
        eqp = np.zeros((B, S, 1), np.float32)              # 1 = equal-power (sin/cos) fades, as routes._join
        valid = np.zeros((B, S), bool)
        kx = np.broadcast_to(np.linspace(-1e5, 1e5, K, dtype=np.float32), (B, S, 2, K)).copy()
        ky, knobs = np.ones((B, S, 2, K), np.float32), False
        xs = np.broadcast_to(np.linspace(-1e5, 1e5, K, dtype=np.float32), (B, S, 3, K)).copy()
        ys = np.ones((B, S, 3, K), np.float32)
        for b, c in enumerate(part):
            for si, s in enumerate(c):
                valid[b, si] = True
                num[b, si] = (offs[s["key"]], lens[s["key"]], s["at"], s["t0"], s["t1"], s.get("rate", 1.0),
                              s.get("fade_in", 0.0), s.get("fade_out", 0.0))
                if s.get("band"):
                    band[b, si] = s["band"]
                eqp[b, si] = 1.0 if s.get("eqp") else 0.0
                for k, nm in enumerate(STEMS):
                    pts = sorted((s.get("gains") or {}).get(nm) or [])
                    if pts:
                        pts = pts + [pts[-1]] * (K - len(pts))           # pad by repeating the last knot
                        xs[b, si, k] = [p[0] for p in pts]
                        xs[b, si, k] += np.arange(K) * 1e-5             # strictly increasing for searchsorted
                        ys[b, si, k] = [p[1] for p in pts]
                for k, nm in enumerate(KNOBS):
                    pts = (s.get("gains") or {}).get(nm)
                    if pts:
                        knobs, pts = True, sorted(pts)
                        pts = pts + [pts[-1]] * (K - len(pts))
                        kx[b, si, k] = np.array([p[0] for p in pts]) + np.arange(K) * 1e-5
                        ky[b, si, k] = [p[1] for p in pts]
        n = torch.from_numpy(num).to(dev)
        off, T, at, t0, t1, rate, fi, fo = [n[..., i:i + 1] for i in range(8)]           # (B, S, 1)
        pos = (at + (t - t0) * rate) * FPS                                               # (B, S, F)
        idx = pos.round()
        live = (t >= t0 - fi) & (t < t1 + fo) & (idx >= 0) & (idx < T) & torch.from_numpy(valid).to(dev)[..., None]
        ep = torch.from_numpy(eqp).to(dev)
        shape = lambda x: torch.where(ep > 0, torch.sin(x * (np.pi / 2)), x)              # equal-power or linear
        env = torch.where(fi > 0, shape(((t - (t0 - fi)) / fi.clamp_min(1e-6)).clamp(0, 1)), torch.ones_like(pos))
        env = env * torch.where(fo > 0, shape((((t1 + fo) - t) / fo.clamp_min(1e-6)).clamp(0, 1)), torch.ones_like(pos))
        env = env * live
        g = _interp(t, torch.from_numpy(xs).to(dev), torch.from_numpy(ys).to(dev))         # (B, S, 3, F)
        w2 = (env[:, :, None] * g) ** 2                                                   # (B, S, 3, F)
        gi = (off + idx.clamp_min(0).minimum((T - 1).clamp_min(0))).long()   # padded segments have T=0                              # (B, S, F)
        mag = bank.index_select(0, gi.reshape(-1)).view(B, S, F, 3, N_MELS).float()      # (B, S, F, 3, 80)
        if knobs:
            q = _interp(t, torch.from_numpy(kx).to(dev), torch.from_numpy(ky).to(dev))    # (B, S, 2, F)
            c = _centres()
            mag *= torch.where(c < 200, q[:, :, 0, :, None], torch.where(c >= 2000, q[:, :, 1, :, None], 1.0))[:, :, :, None]
            del q
        if band.any():                                                                   # frequency splits
            bd = torch.from_numpy(band).to(dev)
            c = _centres()
            keep = ((c >= bd[..., :1]) & (c < torch.where(bd[..., 1:] > 0, bd[..., 1:], torch.full_like(bd[..., 1:], 1e9)))
                    | (bd.sum(-1, keepdim=True) == 0)).float()                                 # (B, S, 80)
            outs.append(torch.einsum("bsfkm,bskf,bsm->bfm", mag * mag, w2, keep))
        else:
            outs.append(torch.einsum("bsfkm,bskf->bfm", mag * mag, w2))
        del mag
        spans = [next((s_["hold"] for s_ in c if s_.get("hold")), None) for c in part]
        if any(spans):                                                     # level held through blends
            c_ = _centres()
            E = outs[-1][..., c_ >= 120].sum(-1)
            outs[-1] = outs[-1] * (hold_gain(E, FPS, spans) ** 2)[..., None]
    return torch.cat(outs)


def render(segments: list[dict], dur: float):
    """Power spectrogram (80, F) of one timeline. Each segment: key, t0/t1 (clip seconds), at (song seconds at t0),
    rate (song seconds per clip second), gains: {stem: [(clip t, gain), ...]} piecewise-linear, fade_in/out (s)."""
    return render_batch([segments], dur)[0].T


def features_batch(P, ticks: int):
    """P (B, F, 80) -> (B, ticks, 6): loudness, low, mid, high (dB, raw), flux, has-audio - the judge's 'heard' inputs."""
    import torch
    global _B
    if _B is None or _B.device != P.device:
        _B = torch.stack([b.float() for b in _bands()]).to(P.device)                     # (3, 80)
    per = int(round(TICK * FPS))
    B = P.shape[0]
    n = min(ticks, P.shape[1] // per)
    X = P[:, :n * per].reshape(B, n, per, N_MELS).mean(2)                            # (B, n, 80)
    h = torch.zeros(B, ticks, 6, device=P.device)
    db = lambda v: 10 * torch.log10(v + 1e-10)
    h[:, :n, 0] = db(X.sum(-1))
    h[:, :n, 1:4] = db(X @ _B.T / _B.sum(-1))
    L = torch.log1p(X.sqrt())
    h[:, 1:n, 4] = (L[:, 1:] - L[:, :-1]).clamp_min(0).mean(-1)
    h[:, :n, 5] = (X.sum(-1) > 1e-8).float()
    return h


def features(P, ticks: int):
    """Single (80, F) spectrogram -> (ticks, 6)."""
    return features_batch(P.T[None], ticks)[0]


# ── validation against what you heard ─────────────────────────────────────────
def _timeline(mo, opt, strip_t0):
    """Segments for options whose moves are fully logged: keep the song, and stem moves on it."""
    route = opt.get("route") or {}
    if route.get("steps"):
        return None
    kind = route.get("kind")
    k = key_for(mo["song"])
    if k is None or kind not in ("keep", "stems_follow", None):
        return None
    gains = {}
    for L in route.get("layers") or []:
        nm = (L.get("name") or "").lower()
        if "drums + bass only" in nm:
            t0, t1 = float(L["t0"]), float(L["t1"])
            gains.setdefault("top", []).extend([(t0 - 0.01, 1.0), (t0 + 0.8, 0.0), (t1, 0.0), (t1 + 0.25, 1.0)])
        else:
            return None                                       # move not modelled yet
    if "top" in gains:
        gains["top"] = [(-1.0, 1.0)] + sorted(gains["top"]) + [(1e4, 1.0)]
    return [{"key": k, "t0": 0.0, "t1": 1e4, "at": None, "gains": gains}]


def validate() -> dict:
    import torch
    from .decisions import DATA, TMAX
    D = torch.load(DATA, weights_only=False)
    ans = json.load(open(os.path.join(HERE, "review", "ab", "answers.json"), encoding="utf-8"))
    opts = {}
    for n, a in enumerate(ans):
        if a.get("kind") != "moment":
            continue
        mo = a["moment"]
        for k, clip in enumerate(mo.get("clips") or []):
            jp = os.path.join(HERE, "review", clip[:-4] + ".json")
            if os.path.exists(jp):
                opts[mo["id"] + "|" + str(n), k] = (mo, json.load(open(jp, encoding="utf-8")))
    # decisions.pt order: options in answers order per moment; rebuild the same order
    seen, rows = {}, []
    for i, mid in enumerate(D["moment"]):
        k = seen.get(mid, 0)
        seen[mid] = k + 1
        rows.append((i, mid, k))
    real = D["x"][..., -6:].numpy()                           # scaled: (dB + 30) / 30 for the first 4
    recs = []
    for i, mid, k in rows:
        # the k-th RATED option of this moment: find it among the moment's clips with a verdict
        mo_opts = sorted(kk for (m_, kk) in opts if m_ == mid)
        if k >= len(mo_opts):
            continue
        mo, opt = opts[(mid, mo_opts[k])]
        seg = _timeline(mo, opt, 0.0)
        if seg is None:
            continue
        ticks = int(real[i, :, 5].sum())
        if ticks < 20:
            continue
        # where in the song does the clip start? search around the logged position (moment time inside the clip)
        best = None
        ats = [float(a) for a in np.arange(float(mo["pos"]) - 14.0, float(mo["pos"]) + 2.0, 0.2) if a >= 0]
        if not ats:
            continue
        H = features_batch(render_batch([[dict(seg[0], at=a)] for a in ats], ticks * TICK + 0.5), TMAX).cpu().numpy()
        for at, h in zip(ats, H):
            c = np.corrcoef(h[:ticks, 0], real[i, :ticks, 0])[0, 1]
            if np.isfinite(c) and (best is None or c > best[0]):
                best = (c, at, h)
        if best is None:
            continue
        recs.append({"i": i, "mid": mid, "ticks": ticks, "offset": round(best[1] - float(mo["pos"]), 2),
                     "gpu": best[2][:ticks], "real": real[i, :ticks], "kind": (opt.get("route") or {}).get("kind")})
    # calibrate gpu raw -> real scaled features on half the moments, test on the other half
    mids = sorted({r["mid"] for r in recs})
    random.Random(5).shuffle(mids)
    half = set(mids[: len(mids) // 2])
    out = {"options compared": len(recs), "moments": len(mids),
           "song offset found (s, median)": float(np.median([r["offset"] for r in recs])) if recs else None}
    names = ("loudness", "low", "mid", "high", "flux")
    for j, nm in enumerate(names):
        tr = [(r["gpu"][:, j], r["real"][:, j]) for r in recs if r["mid"] in half]
        te = [(r["gpu"][:, j], r["real"][:, j]) for r in recs if r["mid"] not in half]
        xa, ya = np.concatenate([a for a, _ in tr]), np.concatenate([b for _, b in tr])
        A = np.vstack([xa, np.ones_like(xa)]).T
        w = np.linalg.lstsq(A, ya, rcond=None)[0]
        xb, yb = np.concatenate([a for a, _ in te]), np.concatenate([b for _, b in te])
        pred = w[0] * xb + w[1]
        out[nm] = {"corr (test moments)": round(float(np.corrcoef(pred, yb)[0, 1]), 3),
                   "mean abs error": round(float(np.abs(pred - yb).mean()), 4), "real spread (std)": round(float(yb.std()), 4),
                   "calibration": [round(float(w[0]), 5), round(float(w[1]), 5)]}
    json.dump(out, open(os.path.join(HERE, "cache", "nn", "gpu_render_check.json"), "w", encoding="utf-8"), indent=1)
    return out


def bench(n: int = 2000) -> dict:
    import torch
    keys = [p[:-4] for p in os.listdir(MEL_DIR) if p.endswith(".npy")][:40]
    rng = random.Random(1)
    cands = []
    for _ in range(n):
        a, b = rng.sample(keys, 2)
        sw = rng.uniform(8, 20)
        cands.append([{"key": a, "t0": 0.0, "t1": sw, "at": rng.uniform(20, 80), "fade_out": rng.choice((0.0, 2.0, 4.0))},
                      {"key": b, "t0": sw, "t1": 30.0, "at": rng.uniform(20, 80), "fade_in": rng.choice((0.0, 2.0, 4.0)),
                       "gains": {"top": [(sw, 0.0), (sw + 4, 1.0)]} if rng.random() < 0.5 else {}}])
    for k in keys:
        song(k)
    features_batch(render_batch(cands[:8], 30.0), 96)                 # warm-up
    torch.cuda.synchronize()
    t0 = time.time()
    for c0 in range(0, n, 512):
        features_batch(render_batch(cands[c0:c0 + 512], 30.0), 96)
    torch.cuda.synchronize()
    dt = time.time() - t0
    # same result as one-at-a-time?
    a = features(render(cands[0], 30.0), 96)
    b = features_batch(render_batch(cands[:3], 30.0), 96)[0]
    return {"candidates": n, "seconds": round(dt, 2), "per_second": round(n / dt, 1),
            "peak GPU MB": round(torch.cuda.max_memory_allocated() / 2**20), "single vs batch max diff": float((a - b).abs().max())}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "validate"
    with _gpu.job(f"gpu_render {cmd}"):
        print(json.dumps({"validate": validate, "bench": bench}[cmd](), indent=1))
