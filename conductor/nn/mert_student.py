"""MERT student (plan stage R2, docs/self_training_plan.md). Training-only, never shipped.

The judge hears more with MERT (5-fold pairs 0.564 -> 0.600, "wrong song" tag AUC 0.69 -> 0.83), but MERT needs
real audio, while self-play renders millions of candidates as spectrograms. So a small student learns to predict
MERT's description of the music (PCA of layers 3 and 6, 0.4 s ticks) from the renderer's power mel spectrogram.
It learns from the library songs alone, with no labels: MERT is the teacher.

  pca       PCA bases from the rated clips' MERT layers 3 and 6 (24 dims each)       -> cache/nn/mert_pca.pt
  targets   MERT over every library song, projected per tick                         -> cache/nn/mert_lib.pt
  train     the student; R^2 on held-out songs and on the rated clips (real audio)   -> models/mert_student.pt
  feats     student features for the rated moment clips and transition clips        -> cache/nn/student_feats.pt

  python -m conductor.nn.mert_student pca|targets|train|feats|all
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as np

from .seam import HERE, MEL_DIR
from .decisions import TMAX, TICK

PCA = os.path.join(HERE, "cache", "nn", "mert_pca.pt")
LIB = os.path.join(HERE, "cache", "nn", "mert_lib.pt")
MODEL = os.path.join(HERE, "models", "mert_student.pt")
FEATS = os.path.join(HERE, "cache", "nn", "student_feats.pt")
LAYER_IX = (0, 1)                       # MERT layers 3 and 6 (mert.LAYERS = 3, 6, 9, 12)
DIMS = 24
SUB = 16                                # spectrogram frames per 0.4 s tick after resampling (40 frames/s)


def pca() -> dict:
    import torch
    from .decisions import DATA
    E = torch.load(os.path.join(HERE, "cache", "nn", "mert_clips.pt"), weights_only=False)["emb"]
    m = torch.load(DATA, weights_only=False)["mask"]
    out = []
    for li in LAYER_IX:
        Z = E[li][m].float().cuda()
        mu = Z.mean(0)
        _, S, V = torch.pca_lowrank(Z - mu, q=DIMS, center=False)
        P = (Z - mu) @ V[:, :DIMS]
        out.append({"mu": mu.cpu(), "V": V[:, :DIMS].cpu(), "sd": (P.std(0) + 1e-6).cpu(),
                    "explained": float((S[:DIMS] ** 2).sum() / ((Z - mu) ** 2).sum())})
    torch.save(out, PCA)
    return {"layers": [3, 6][: len(out)], "dims": DIMS, "variance explained": [round(o["explained"], 3) for o in out]}


def _project(H, P):
    """H (L, B, T, 768) MERT ticks -> (B, T, 48) standardised PCA features (layers 3 and 6)."""
    return __import__("torch").cat([((H[li].float() - p["mu"].cuda()) @ p["V"].cuda()) / p["sd"].cuda()
                                    for li, p in zip(LAYER_IX, P)], -1)


def targets(batch: int = 4, limit: int | None = None) -> dict:
    """MERT hears every library song once, in 38.4 s chunks; per tick PCA features -> {key: (ticks, 48) fp16}."""
    import torch
    from . import wave as Wv
    from .mert import load, embed_audio, SR
    from .gpu import release
    P = [{k: v for k, v in p.items()} for p in torch.load(PCA, weights_only=False)]
    keys = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(MEL_DIR, "*.npy")))
    keys = [k for k in keys if os.path.exists(os.path.join(Wv.WAV_DIR, k + ".npy"))]
    keys = keys[:limit] if limit else keys
    out = torch.load(LIB, weights_only=False) if os.path.exists(LIB) else {}
    from .conductor_net import parsec_running
    polite = parsec_running()
    model = load()
    N = int(TMAX * TICK * SR)
    t0 = time.time()
    for i, k in enumerate(keys):
        if k in out:
            continue
        y = Wv.song(k).float().sum(0)
        n = len(y)
        ch = -(-n // N)
        y = torch.nn.functional.pad(y, (0, ch * N - n)).view(ch, N)
        lens = [min(N, n - c * N) for c in range(ch)]
        feats = []
        for b in range(0, ch, batch):
            H = embed_audio(model, y[b:b + batch], lens[b:b + batch])
            feats.append(_project(H, P).reshape(-1, 2 * DIMS))
            if polite:                                          # leave the GPU gaps for Parsec
                torch.cuda.synchronize()
                time.sleep(0.15)
        ticks = int(n / SR / TICK)
        out[k] = torch.cat(feats)[:ticks].half().cpu()
        Wv._W.pop(k, None)
        if i % 50 == 0:
            print(f"{i}/{len(keys)} songs, {time.time() - t0:.0f}s", flush=True)
            torch.save(out, LIB)
    del model
    release(Wv)
    torch.save(out, LIB)
    return {"songs": len(out), "seconds": round(time.time() - t0)}


def _logmel_ticks(power, ticks):
    """power mel (80, F) at the renderer's ~43 frames/s -> log power (80, ticks * SUB) at 40 frames/s."""
    import torch
    x = torch.log(power.float().clamp_min(0) + 1e-4)
    return torch.nn.functional.interpolate(x[None], size=ticks * SUB, mode="linear", align_corners=False)[0]


def student(d: int = 192):
    import torch
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, dil):
            super().__init__()
            self.c = nn.Conv1d(d, d, 3, padding=dil, dilation=dil)
            self.n = nn.GroupNorm(8, d)

        def forward(self, x):
            return x + self.c(nn.functional.gelu(self.n(x)))

    class Student(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Conv1d(80, d, 5, padding=2)
            self.frames = nn.Sequential(*[Block(2 ** i) for i in range(6)])          # ~3 s of context at 40 fps
            self.ticks = nn.Sequential(*[Block(2 ** i) for i in range(4)])           # +-6 s more at tick rate
            self.out = nn.Conv1d(d, 2 * DIMS, 1)

        def forward(self, x):                                                        # (B, 80, ticks * SUB)
            h = self.frames(self.inp(x))
            h = nn.functional.avg_pool1d(h, SUB)
            return self.out(self.ticks(h)).transpose(1, 2)                           # (B, ticks, 48)
    return Student()


def _held_out(k: str) -> bool:
    return int(k[:8], 16) % 10 == 0 if all(c in "0123456789abcdef" for c in k[:8]) else hash(k) % 10 == 0


def train(steps: int = 4000, batch: int = 48, polite: bool | None = None) -> dict:
    import torch
    from .conductor_net import parsec_running
    polite = parsec_running() if polite is None else polite
    lib = torch.load(LIB, weights_only=False)
    keys = sorted(k for k in lib if lib[k].shape[0] >= TMAX + 1)
    # every song on the GPU at once: log power mel (renderer's domain: sum of stem powers) + MERT targets per tick
    X, Y, off = [], [], [0]
    for k in keys:
        m = torch.from_numpy(np.load(os.path.join(MEL_DIR, k + ".npy"))).cuda().float()      # (3, 80, F) magnitude
        T = lib[k].shape[0]
        X.append(_logmel_ticks((m ** 2).sum(0), T).half())
        Y.append(lib[k].cuda())
        off.append(off[-1] + T)
    Xb, Yb = torch.cat(X, 1), torch.cat(Y)                                                    # (80, Tsum*SUB), (Tsum, 48)
    del X, Y
    xmu, xsd = Xb.float().mean(1, keepdim=True), Xb.float().std(1, keepdim=True) + 1e-3
    lens = torch.tensor([lib[k].shape[0] for k in keys], device="cuda")
    starts = torch.tensor(off[:-1], device="cuda")
    ho = torch.tensor([_held_out(k) for k in keys], device="cuda")
    tr_s, va_s = (~ho).nonzero().squeeze(1), ho.nonzero().squeeze(1)
    ar = torch.arange(TMAX, device="cuda")
    arf = torch.arange(TMAX * SUB, device="cuda")

    def window(songs, gen=None):
        t0 = (torch.rand(len(songs), device="cuda", generator=gen) * (lens[songs] - TMAX).float()).long() + starts[songs]
        x = Xb[:, (t0[:, None] * SUB + arf[None]).reshape(-1)].view(80, len(songs), -1).permute(1, 0, 2)
        return (x.float() - xmu) / xsd, Yb[(t0[:, None] + ar[None])].float()

    net = student().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.05)
    g = torch.Generator(device="cuda").manual_seed(0)
    vs = va_s[torch.randint(len(va_s), (256,), device="cuda", generator=g)]
    xv, yv = window(vs, g)

    def r2(pred, y):
        return float(1 - ((pred - y) ** 2).sum() / ((y - y.mean((0, 1))) ** 2).sum())
    t0 = time.time()
    hist = []
    for step in range(steps):
        b = tr_s[torch.randint(len(tr_s), (batch,), device="cuda")]
        x, y = window(b)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = ((net(x).float() - y) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if polite and step % 10 == 0:
            torch.cuda.synchronize()
            time.sleep(0.05)
        if step % 500 == 0 or step == steps - 1:
            net.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                hist.append((step, round(r2(net(xv).float(), yv), 3)))
            net.train()
            print(f"step {step} loss {float(loss):.3f} held-out songs R2 {hist[-1][1]}", flush=True)
    net.eval()
    torch.save({"state": net.state_dict(), "xmu": xmu.cpu(), "xsd": xsd.cpu()}, MODEL)
    rep = {"songs": len(keys), "held-out songs": int(ho.sum()), "steps": steps, "secs": round(time.time() - t0),
           "held-out songs R2 (per step)": hist}
    rep.update(_clip_check(net, xmu, xsd))
    return rep


def _clip_mel(path, ticks, off_ticks=0):
    """Real clip audio -> power mel at the renderer's settings -> (80, ticks * SUB) log power, shifted by off_ticks."""
    import torch
    from .seam import _decode, _melspec
    y = torch.from_numpy(_decode(path)).cuda()
    p = _melspec()(y) ** 2                                                       # (80, F) power
    T = max(1, int(p.shape[-1] / (22050 / 512) / TICK))
    x = _logmel_ticks(p, T)
    out = torch.full((80, ticks * SUB), float(np.log(1e-4)), device="cuda")
    s0 = off_ticks * SUB
    src = x[:, max(0, -s0): max(0, -s0) + ticks * SUB - max(0, s0)]
    out[:, max(0, s0): max(0, s0) + src.shape[1]] = src
    return out


def _clip_check(net, xmu, xsd) -> dict:
    """Domain check: the student on the rated clips' real audio vs MERT on the same audio."""
    import torch
    from .mert import _clips
    from .decisions import DATA
    P = torch.load(PCA, weights_only=False)
    E = torch.load(os.path.join(HERE, "cache", "nn", "mert_clips.pt"), weights_only=False)["emb"]
    m = torch.load(DATA, weights_only=False)["mask"].cuda()
    clips = _clips()
    pr, tg = [], []
    with torch.no_grad():
        for i in range(0, len(clips), 32):
            x = torch.stack([_clip_mel(c, TMAX) for c in clips[i:i + 32]])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pr.append(net((x - xmu.cuda()) / xsd.cuda()).float())
            tg.append(_project(E[:, i:i + 32].cuda(), P))
    pr, tg = torch.cat(pr)[m], torch.cat(tg)[m]
    return {"rated clips (real audio) R2": round(float(1 - ((pr - tg) ** 2).sum() / ((tg - tg.mean(0)) ** 2).sum()), 3)}


def load_student():
    import torch
    ck = torch.load(MODEL, weights_only=False)
    net = student().cuda()
    net.load_state_dict(ck["state"])
    net.eval()
    return net, ck["xmu"].cuda(), ck["xsd"].cuda()


def feats() -> dict:
    """Student features for every rated moment clip (decisions.pt order) and transition clip (transition_test order),
    aligned the same way their 'heard' features are."""
    import torch
    from .mert import _clips
    from . import transition_test as TT
    net, xmu, xsd = load_student()

    def run(items):
        out = []
        with torch.no_grad():
            for i in range(0, len(items), 32):
                x = torch.stack([_clip_mel(p, TMAX, k) for p, k in items[i:i + 32]])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out.append(net((x - xmu) / xsd).float().half().cpu())
        return torch.cat(out)
    mom = run([(c, 0) for c in _clips()])
    tr = run(TT.clip_items())
    torch.save({"moments": mom, "transitions": tr}, FEATS)
    return {"moment clips": list(mom.shape), "transition clips": list(tr.shape)}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    from .gpu import job
    steps = {"pca": [pca], "targets": [targets], "train": [train], "feats": [feats], "all": [pca, targets, train, feats]}[cmd]
    for f in steps:
        with job(f"mert_student {f.__name__}", need_mb=5000):
            print(json.dumps(f(), indent=1), flush=True)
