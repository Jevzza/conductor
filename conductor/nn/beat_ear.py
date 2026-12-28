"""Hears whether what comes in is on the beat (2026-12-25). Training only, never shipped; join_ear.py listens through it.

The listeners of cohere.py learned the 3,400 off-beat examples they had by heart (0.80 on new songs, then 0.73 as they went on). This
one does nothing else, reads time four times finer, and has ten times the examples: the net's own blends as they are, and the same with
everything that comes in 40-150 ms or half a beat out. The songs it is tested on (cohere.val_song, the exam's) are in none of them.

  python -m conductor.nn.beat_ear train NAME [steps] [seed]     cache/nn/joins_broken3 -> cache/nn/tries/beat_NAME.pt
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as np

from . import cohere as C
from .seam import OUT

DATA, TEST = os.path.join(OUT, "joins_broken3"), os.path.join(OUT, "joins_broken2")
A, N = C.J - 176, 768                           # frames read: 4.1 s before the join begins to 13.8 s after
D = 192


def build():
    import torch
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, a, b, stride):
            super().__init__()
            self.f = nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.GroupNorm(8, b), nn.GELU(),
                                   nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.GroupNorm(8, b))
            self.s = nn.Conv2d(a, b, 1, stride, bias=False)

        def forward(self, x):
            return nn.functional.gelu(self.f(x) + self.s(x))

    class BeatNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn = nn.Sequential(nn.Conv2d(2, 32, 5, (2, 1), 2), nn.GELU(), Block(32, 48, (2, 1)), Block(48, 96, 2), Block(96, 128, (2, 1)))
            self.lin = nn.Sequential(nn.Conv1d(128 * 5, D, 1), nn.GELU(), nn.Conv1d(D, D, 4, 2, 1))   # time / 4: 93 ms a token, its phase inside
            self.pos = nn.Parameter(torch.randn(1, N // 4, D) * 0.02)
            lay = nn.TransformerEncoderLayer(D, 6, 4 * D, dropout=0.15, batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(lay, 5, enable_nested_tensor=False)
            self.att, self.head = nn.Linear(D, 1), nn.Linear(D, 1)

        def forward(self, x, ok):
            h = self.lin(self.cnn(x).flatten(1, 2)).transpose(1, 2) + self.pos
            pad = ~(ok[:, 2::4] | ok[:, ::4])
            pad[:, (C.J - A) // 4] = False
            h = self.tf(h, src_key_padding_mask=pad)
            a = self.att(h).float().masked_fill(pad[..., None], -1e4)
            return self.head((torch.softmax(a, 1) * h.float()).sum(1))[:, 0]
    return BeatNet()


def read(x, ok):
    """ln power (b, 80, N), frames that exist -> the net's two pictures: the sound, and what starts in it"""
    import torch
    m = ok[:, None].float()
    x = (x - (x * m).sum((1, 2), keepdim=True) / (m.sum((1, 2), keepdim=True) * C.N_MELS).clamp(min=1)) * m
    d = torch.zeros_like(x)
    d[..., 1:] = (x[..., 1:] - x[..., :-1]).clamp(min=0) * m[..., 1:] * m[..., :-1]
    return torch.stack([x / 2, d], 1)


def load(path):
    import torch
    n = build().cuda()
    n.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["state"])
    return n.eval()


def score(net, P, ok, k=64):
    """power (b, 80, >= A + N) as cohere.windows gives it -> how much on the beat (b)"""
    import torch
    out = []
    for i in range(0, len(P), k):
        o = ok[i:i + k, A:A + N]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(net(read(torch.log(P[i:i + k, :, A:A + N].float() + C.EPS), o), o).float())
    return torch.cat(out)


def pairs(folder, val, dev="cuda"):
    import torch
    X, M = [], []
    for f in sorted(glob.glob(os.path.join(folder, "*.pt"))):
        d = torch.load(f, map_location="cpu", weights_only=False, mmap=True)
        i = [n for n, q in enumerate(d["meta"]) if C.val_song(q[0]) == val]
        X.append(d["x"][i][..., A:A + N].clone().to(dev))
        M += [d["meta"][n] for n in i]
    t = torch.arange(A, A + N)[None]
    ok = (t >= torch.tensor([q[3] for q in M])[:, None]) & (t < torch.tensor([q[4] for q in M])[:, None])
    return torch.cat(X), ok.to(dev), M


def ask(net, X, O):
    import torch
    r = []
    for v in (0, 1):
        for i in range(0, len(X), 64):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                r.append(net(read(X[i:i + 64, v].float() * C.Q1 - C.Q0, O[i:i + 64]), O[i:i + 64]).float())
    r = torch.cat(r).cpu().numpy()
    return r[:len(X)], r[len(X):]


def report(a, b, M):
    k, o = np.array([q[1] for q in M]), {"all": round(float((a > b).mean()), 3), "any place": C._auc(a, b), "n": len(a)}
    for q in np.unique(k):
        o[str(q)] = round(float((a > b)[k == q].mean()), 3)
    if len(M[0]) > 6:
        s = np.abs([q[6] for q in M])
        for lo, hi in ((.04, .07), (.07, .1), (.1, .151), (.151, 9)):
            c = (s >= lo) & (s < hi)
            o[f"{int(lo * 1000)}-{int(hi * 1000)} ms" if hi < 9 else "half a beat"] = [round(float((a > b)[c].mean()), 3), int(c.sum())]
    return o


def train(name, steps=16000, seed=1, n=56, lr=4e-4):
    import torch
    F = torch.nn.functional
    torch.backends.cuda.matmul.allow_tf32 = True
    t0 = time.time()
    X, O, M = pairs(DATA, False)
    XV, OV, MV = pairs(DATA, True)
    XT, OT, MT = pairs(TEST, True)
    # the try is stopped on half the held-back songs and told on the other half
    half = np.array([hash_(q[0]) for q in MV]) < 4
    print(f"{len(X)} pairs in {len({q[0] for q in M})} songs; {len(XV)} in {len({q[0] for q in MV})} songs held back; {torch.cuda.memory_allocated() / 2**30:.1f} GB", flush=True)
    assert not {q[0] for q in M} & ({q[0] for q in MV} | {q[0] for q in MT}), "a test song among the examples"
    torch.manual_seed(seed)
    net, ema = build().cuda(), build().cuda().eval()
    ema.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.08, fused=True)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.08)
    g = torch.Generator("cuda").manual_seed(seed)
    R = lambda *s: torch.rand(*s, device="cuda", generator=g)
    best, flat, hist = None, 0, []
    f = torch.arange(N, device="cuda", dtype=torch.float32)[None]
    band = torch.arange(C.N_MELS, device="cuda")[None]
    for step in range(1, steps + 1):
        i = torch.randint(len(X), (n,), device="cuda", generator=g)
        # both of a pair alike: a little faster or slower, earlier or later, higher or lower, a band missing, louder or softer
        r, c = 1 + 0.16 * (R(n, 1) - 0.5), C.J - A
        p = c + (f - c) * r + (R(n, 1) - 0.5) * 60
        lo = p.floor().clamp(0, N - 2)
        w, q = (p - lo).clamp(0, 1), lo.long()
        o = O[i].gather(1, q) & O[i].gather(1, q + 1) & (p >= 0) & (p <= N - 1)
        x = X[i].flatten(1, 2).float() * C.Q1 - C.Q0
        ix = q[:, None].expand(-1, 2 * C.N_MELS, -1)
        x = (x.gather(2, ix) * (1 - w[:, None]) + x.gather(2, ix + 1) * w[:, None]).view(n, 2, C.N_MELS, N)
        up = torch.randint(-3, 4, (n, 1), device="cuda", generator=g)
        x = x.gather(2, (band + up).clamp(0, C.N_MELS - 1)[:, None, :, None].expand(-1, 2, -1, N))
        f0 = (R(n, 1) * 64).long()
        x = x.masked_fill(((R(n, 1) < 0.4) & (band >= f0) & (band < f0 + 14))[:, None, :, None], float(np.log(C.EPS)))
        x = (x + (R(n, 1, 1, 1) - 0.7) * 5).clamp(min=float(np.log(C.EPS)))
        o2 = o.repeat(2, 1)
        x = torch.cat([x[:, 0], x[:, 1]])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s = net(read(x, o2), o2)
        s = s.float()
        a, b = s[:n], s[n:]
        loss = F.softplus(-(a - b)).mean() + 0.5 * F.binary_cross_entropy_with_logits(s, torch.cat([torch.full_like(a, .95), torch.full_like(b, .05)]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)):
            opt.step()
        sch.step()
        with torch.no_grad():
            d = min(0.999, step / (step + 20))
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.lerp_(pn, 1 - d)
        if step % 1000 == 0 or step == steps:
            a_, b_ = ask(ema, XV, OV)
            sc = float((a_ > b_)[half].mean())
            k = torch.arange(0, len(X), max(1, len(X) // 1500), device="cuda")
            ta, tb = ask(ema, X[k], O[k])
            h = {"step": step, "loss": round(loss.item(), 3), "songs it knows": round(float((ta > tb).mean()), 3), "chosen on": round(sc, 3),
                 "never looked at": report(a_[~half], b_[~half], [q for q, z in zip(MV, half) if not z]), "mark's pairs": report(*ask(ema, XT, OT), MT), "min": round((time.time() - t0) / 60, 1)}
            hist.append(h)
            print(json.dumps(h), flush=True)
            if best is None or sc > best[0] + 1e-3:
                best, flat = (sc, step, {k_: v.detach().cpu().clone() for k_, v in ema.state_dict().items()}), 0
            else:
                flat += 1
            if flat >= 5:
                print("flat for 5 looks: stopping", flush=True)
                break
    p = os.path.join(OUT, "tries", f"beat_{name}.pt")
    torch.save({"state": best[2], "step": best[1]}, p)
    json.dump(hist, open(p[:-3] + ".json", "w", encoding="utf-8"), indent=1)
    print("BEST", json.dumps(next(h for h in hist if h["step"] == best[1])), flush=True)


def hash_(k):
    import hashlib
    return int(hashlib.md5(("half" + k).encode()).hexdigest(), 16) % 8


if __name__ == "__main__":
    from .gpu import job
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    with job("beat ear", need_mb=6000):
        train(sys.argv[2], *(int(v) for v in sys.argv[3:5]))
