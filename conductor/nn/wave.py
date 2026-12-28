"""GPU waveform renderer (2026-12-08): real audio mixes of candidate moves, for teachers that listen (MERT).

Same timeline spec as gpu_render (segments: key, t0/t1, at, rate, gains per stem, fades), but the output is a
24 kHz mono waveform built on the GPU from per-song stem audio - drums, bass, top (= mix - drums+bass) - so a
song change, a crossfade or a stem drop is mixed exactly as samples, batched.

  prep      decode each song's stems once to cache/nn/wav24/<key>.npy (3, N) fp16   (one-off data prep, low priority)
  python -m conductor.nn.wave prep | bench
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

from .seam import HERE, MEL_DIR

SR = 24000
WAV_DIR = os.path.join(HERE, "cache", "nn", "wav24")
CTRL = 100                                     # gain control rate (Hz), upsampled to audio rate on the GPU
_W: dict = {}


def _decode(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.float32)


def _prep_one(key):
    out = os.path.join(WAV_DIR, key + ".npy")
    if os.path.exists(out):
        return 0
    d = json.load(open(os.path.join(HERE, "cache", key + ".json"), encoding="utf-8"))
    from .. import pathmap
    mix = _decode(pathmap.local(d["path"]))
    dr = _decode(os.path.join(HERE, "cache", "stems", key + "_drums.flac"))
    rh = _decode(os.path.join(HERE, "cache", "stems", key + "_rhythm.flac"))
    L = min(len(mix), len(dr), len(rh))
    np.save(out + ".tmp.npy", np.stack([dr[:L], rh[:L] - dr[:L], mix[:L] - rh[:L]]).astype(np.float16))
    os.replace(out + ".tmp.npy", out)
    return 1


def prep(threads: int = 3) -> dict:
    from concurrent.futures import ThreadPoolExecutor
    from ..train_libs import _low_priority
    _low_priority()
    os.makedirs(WAV_DIR, exist_ok=True)
    keys = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(MEL_DIR, "*.json")))
    t0, n = time.time(), 0
    with ThreadPoolExecutor(threads) as ex:
        def one(key):
            try:
                return _prep_one(key)
            except Exception as e:                        # 2026-12-12: one song whose file is gone stopped the rest
                print(f"skip {key}: {e!r}"[:200], flush=True)
                return 0
        for k, r in enumerate(ex.map(one, keys)):
            n += r
            if k % 50 == 0:
                print(f"{k}/{len(keys)} {time.time() - t0:.0f}s", flush=True)
    return {"songs": len(keys), "decoded now": n, "seconds": round(time.time() - t0)}


def song(key):
    import torch
    if key in _W:
        _W[key] = _W.pop(key)                     # most recently used goes last
    else:
        while len(_W) >= MAX_SONGS:               # keep VRAM bounded (~35 MB a song); oldest out first
            _W.pop(next(iter(_W)))
        _W[key] = torch.from_numpy(np.load(os.path.join(WAV_DIR, key + ".npy"))).cuda()
    return _W[key]


MAX_SONGS = 32


from . import gpu as _gpu                      # noqa: E402
_gpu.register(sys.modules[__name__], "_W")


def render_batch(cands, dur: float, chunk: int = 16):
    """(B, N) 24 kHz mono waveforms of timelines (segment spec as gpu_render.render_batch)."""
    import torch
    import torch.nn.functional as Fn
    from .gpu_render import _interp, STEMS, KNOBS
    keys = sorted({s["key"] for c in cands for s in c})
    bank = torch.cat([song(k) for k in keys], -1)                                   # (3, Nsum) fp16
    lens = [song(k).shape[-1] for k in keys]
    offs = dict(zip(keys, np.cumsum([0] + lens[:-1]).tolist()))
    lens = dict(zip(keys, lens))
    N = int(dur * SR)
    C = int(dur * CTRL) + 2
    tc = torch.arange(C, device="cuda", dtype=torch.float32) / CTRL
    ts = torch.arange(N, device="cuda", dtype=torch.float64) / SR
    S = max(len(c) for c in cands)
    K = max([2] + [len(p) for c in cands for s in c for p in (s.get("gains") or {}).values()])
    outs = []
    for c0 in range(0, len(cands), chunk):
        part = cands[c0:c0 + chunk]
        B = len(part)
        num = np.zeros((B, S, 8), np.float64)
        band = np.zeros((B, S, 2), np.float32)            # 2026-12-09: kept frequencies (lo, hi Hz); 0 = all
        eqp = np.zeros((B, S, 1), np.float32)             # equal-power fades
        valid = np.zeros((B, S), bool)
        kx = np.broadcast_to(np.linspace(-1e5, 1e5, K, dtype=np.float32), (B, S, 2, K)).copy()
        ky, turned = np.ones((B, S, 2, K), np.float32), np.zeros((B, S), bool)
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
                        pts = pts + [pts[-1]] * (K - len(pts))
                        xs[b, si, k] = np.array([p[0] for p in pts]) + np.arange(K) * 1e-5
                        ys[b, si, k] = [p[1] for p in pts]
                for k, nm in enumerate(KNOBS):                    # low / high knobs, as gpu_render
                    pts = (s.get("gains") or {}).get(nm)
                    if pts:
                        pts = sorted(pts)
                        pts = pts + [pts[-1]] * (K - len(pts))
                        turned[b, si] = True
                        kx[b, si, k] = np.array([p[0] for p in pts]) + np.arange(K) * 1e-5
                        ky[b, si, k] = [p[1] for p in pts]
        n = torch.from_numpy(num).cuda()
        off, T, at, t0, t1, rate, fi, fo = [n[..., i:i + 1] for i in range(8)]
        # control-rate envelope x stem gains, then linear upsample to audio rate
        tcf, t0f, t1f, fif, fof = tc, t0.float(), t1.float(), fi.float(), fo.float()
        ep = torch.from_numpy(eqp).cuda()
        shape = lambda x: torch.where(ep > 0, torch.sin(x * (np.pi / 2)), x)             # equal-power or linear
        env = torch.where(fif > 0, shape(((tcf - (t0f - fif)) / fif.clamp_min(1e-6)).clamp(0, 1)), torch.ones_like(tcf).expand(B, S, C))
        env = env * torch.where(fof > 0, shape((((t1f + fof) - tcf) / fof.clamp_min(1e-6)).clamp(0, 1)), torch.ones_like(env))
        env = env * ((tcf >= t0f - fif) & (tcf < t1f + fof)) * torch.from_numpy(valid).cuda()[..., None]
        g = _interp(tc, torch.from_numpy(xs).cuda(), torch.from_numpy(ys).cuda()) * env[:, :, None]   # (B, S, 3, C)
        g = Fn.interpolate(g.reshape(B * S, 3, C), size=N, mode="linear", align_corners=False).view(B, S, 3, N)
        pos = ((at + (ts - t0) * rate) * SR).round()                                  # (B, S, N) float64
        ok = (pos >= 0) & (pos < T)
        gi = (off + pos.clamp(min=0).minimum((T - 1).clamp(min=0))).long()   # padded segments have T=0
        y = torch.zeros(B, N, device="cuda")
        bd = torch.from_numpy(band).cuda()
        has = bd.sum(-1) > 0                                                          # (B, S) segments with a split
        if has.any():
            f = torch.fft.rfftfreq(N, 1 / SR).to("cuda")
            hi = torch.where(bd[..., 1] > 0, bd[..., 1], torch.full_like(bd[..., 1], 1e9))
            keep = ((f >= bd[..., :1]) & (f < hi[..., None]))[has].float()           # (n, N//2+1)
        for k in range(3):                                                            # 3 stems, keeps memory flat
            c = bank[k][gi].float() * ok * g[:, :, k]                                 # (B, S, N)
            if has.any():                                                             # band splits in the frequency domain
                c[has] = torch.fft.irfft(torch.fft.rfft(c[has]) * keep, n=N)
            if turned.any():
                w = torch.from_numpy(turned).cuda()
                q = _interp(tc, torch.from_numpy(kx).cuda()[w], torch.from_numpy(ky).cuda()[w])                 # (n, 2, C)
                q = Fn.interpolate(q, size=N, mode="linear", align_corners=False)
                f_ = torch.fft.rfftfreq(N, 1 / SR).to("cuda")
                Z = torch.fft.rfft(c[w])
                c[w] += (q[:, 0] - 1) * torch.fft.irfft(Z * (f_ < 200), n=N) + (q[:, 1] - 1) * torch.fft.irfft(Z * (f_ >= 2000), n=N)
                del Z, q
            y += c.sum(1)
            del c
        spans = [next((s_["hold"] for s_ in c_ if s_.get("hold")), None) for c_ in part]
        if any(spans):                                                     # level held through blends (as routes)
            from .gpu_render import hold_gain
            hop = int(0.0125 * SR)
            Y = torch.fft.rfft(y)
            Y[:, :int(120 * N / SR)] = 0
            yh = torch.fft.irfft(Y, n=N)
            E = (yh[:, :N // hop * hop].view(B, -1, hop) ** 2).mean(-1)
            g = hold_gain(E, SR / hop, spans)
            g = Fn.interpolate(g[:, None], size=N, mode="linear", align_corners=False)[:, 0]
            y = 0.98 * torch.tanh(y * g / 0.98)
        outs.append(y)
    return torch.cat(outs)


def bench(n: int = 256) -> dict:
    import random
    import torch
    keys = [os.path.basename(p)[:-4] for p in glob.glob(os.path.join(WAV_DIR, "*.npy")) if not p.endswith(".tmp.npy")][:20]
    rng = random.Random(1)
    cands = []
    for _ in range(n):
        a, b = rng.sample(keys, 2)
        sw = rng.uniform(8, 20)
        cands.append([{"key": a, "t0": 0.0, "t1": sw, "at": rng.uniform(20, 60), "fade_out": 2.0},
                      {"key": b, "t0": sw, "t1": 30.0, "at": rng.uniform(20, 60), "fade_in": 2.0,
                       "gains": {"top": [(sw, 0.0), (sw + 4, 1.0)]}}])
    for k in keys:
        song(k)
    render_batch(cands[:4], 30.0)
    torch.cuda.synchronize()
    t0 = time.time()
    for c0 in range(0, n, 64):
        render_batch(cands[c0:c0 + 64], 30.0)
    torch.cuda.synchronize()
    dt = time.time() - t0
    return {"clips": n, "per_second": round(n / dt, 1), "peak GPU MB": round(torch.cuda.max_memory_allocated() / 2**20)}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "bench"
    if cmd == "prep":
        print(json.dumps(prep(), indent=1))
    else:
        with _gpu.job(f"wave {cmd}"):
            print(json.dumps({"bench": bench}[cmd](), indent=1))
