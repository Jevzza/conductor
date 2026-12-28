"""The net's own hearing (2026-12-25 user: "Why can't the net hear the full blends? I feel like it should, so that it actually learns
what the music sounds like and how it should sound").

Until now the net got every candidate as six loudness numbers every 0.4 s, while its teacher hears the whole spectrogram: two draws of
one kind of blend look the same to it. Here: the rendered spectrogram around the join, every frame (43 a second, 80 bands), from
BEFORE s ahead of its first sound to AFTER s past it. Part of the one net (its weights ship inside conductor_net's file).

  python -m conductor.nn.net_ear gen SHARD LANDINGS      -> cache/nn/net_ear/SHARD.pt   (blends at one landing + the join teacher's score)
  python -m conductor.nn.net_ear test [steps]            can it pick the better blend of one landing, on songs it never heard?
                                                         full hearing against the rough numbers, same data, same size of answer
"""
from __future__ import annotations

import glob
import json
import os
import random
import sys
import time

import numpy as np

from .seam import HERE

DIR = os.path.join(HERE, "cache", "nn", "net_ear")
BEFORE, AFTER = 3.0, 13.0
D, VEC = 128, 16                               # its inner width; what it tells the net about one join (+ its own score)
Q0, Q1 = 9.3, 0.1                              # stored spectra: ln(power + 1e-4) in steps of 0.1, one byte (as cohere.py)
KINDS = ("fill1", "layer*", "short", "dj*", "layer*", "short", "mix", "strip2", "layer*", "strip4", "layer*", "dj*")
ON = os.environ.get("CONDUCTOR_NET_EAR", "0") == "1"
FILE = os.path.join(DIR, "ear.pt")             # the frozen weights a training run puts into its net's own file
NCOL = VEC + 1                                 # inputs of the net per move: what it heard, how good a join it is
SILENT = ("keep", "stem remix", "layer", "insert")   # no join in these (an insert was never practised): zeros
PER = 17                                       # frames per rough tick (0.4 s)


def width() -> int:
    from .gpu_render import FPS
    return int((BEFORE + AFTER) * FPS) // 8 * 8


def cut(P, at):
    """P (B, F, 80) power, where each join begins (s) -> (B, 80, W) one byte a value, 0 = no sound there."""
    import torch
    from .gpu_render import FPS
    c = torch.round((torch.as_tensor(at, device=P.device, dtype=torch.float32) - BEFORE) * FPS).long()
    ix = c[:, None] + torch.arange(width(), device=P.device)[None]
    ok = (ix >= 0) & (ix < P.shape[1])
    x = P.gather(1, ix.clamp(0, P.shape[1] - 1)[..., None].expand(-1, -1, P.shape[2])).transpose(1, 2).float()
    return (((torch.log(x + 1e-4) + Q0) / Q1).round().clamp(1, 255) * ok[:, None]).to(torch.uint8)


def level(X):
    """one byte -> log power, the window's own mean taken off; and which frames exist"""
    ok = X[:, 0] > 0
    x = X.float() * Q1 - Q0
    m = ok[:, None].float()
    return (x - (x * m).sum((1, 2), keepdim=True) / (m.sum((1, 2), keepdim=True) * 80).clamp(min=1)) * m, ok


def build(rough: bool = False, kinds: int = 0, d: int = D):
    """(X (B, 80, W) bytes, length s (B,), kind one-hot or None) -> (B, VEC) what it heard, (B,) how good a join it is.
    rough: the same head on what the net had until now (loudness, low, mid, high, change every 0.4 s)."""
    import torch
    import torch.nn as nn
    from .gpu_render import FPS, _bands

    def block(a, b, s):
        return nn.Sequential(nn.Conv2d(a, b, 3, s, 1, bias=False), nn.GroupNorm(8, b), nn.GELU(), nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.GroupNorm(8, b), nn.GELU())

    class NetEar(nn.Module):
        def __init__(self):
            super().__init__()
            self.step = PER if rough else 4                                     # frames per token
            if rough:
                self.register_buffer("bands", torch.stack([b.float() for b in _bands()]), persistent=False)
                self.lin = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
            else:
                self.cnn = nn.Sequential(nn.Conv2d(1, 24, 5, 2, 2), nn.GELU(), block(24, 48, 2), block(48, 96, (2, 1)), block(96, 96, (2, 1)))
                self.lin = nn.Linear(96 * 5, d)
            n = -(-width() // self.step)
            self.pos = nn.Parameter(torch.randn(1, n, d) * 0.02)
            lay = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(lay, 2, enable_nested_tensor=False)
            self.say = nn.Sequential(nn.Linear(4 * d + 1 + kinds, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, VEC))
            self.good = nn.Sequential(nn.GELU(), nn.Linear(VEC, d), nn.GELU(), nn.Linear(d, 1))

        def forward(self, X, dur, kind=None):
            x, ok = level(X)
            if rough:
                T = x.shape[-1] // PER
                p = torch.exp(X[..., :T * PER].float() * Q1 - Q0).view(len(X), 80, T, PER).mean(-1).transpose(1, 2)    # (B, T, 80) power
                h = torch.cat([p.sum(-1, keepdim=True), p @ self.bands.T / self.bands.sum(-1)], -1).clamp_min(1e-6).log10()
                L = torch.log1p(p.sqrt())
                fx = torch.nn.functional.pad((L[:, 1:] - L[:, :-1]).clamp_min(0).mean(-1), (1, 0))
                h = self.lin(torch.cat([h - h.mean(1, keepdim=True), fx[..., None]], -1))
                live = ok[:, :T * PER].view(len(X), T, PER).any(-1)
            else:
                h = self.lin(self.cnn(x[:, None] / 2.0).flatten(1, 2).transpose(1, 2))
                live = ok[:, ::4][:, :h.shape[1]]
            pad = ~live
            pad[:, int(BEFORE * FPS / self.step)] = False
            h = self.tf(h + self.pos[:, :h.shape[1]], src_key_padding_mask=pad).float()
            t = (torch.arange(h.shape[1], device=h.device) + 0.5) * self.step / FPS - BEFORE
            du = dur.float().clamp(0, 14)[:, None]

            def part(a, b):
                k = ((t[None] >= a) & (t[None] < b) & live).float()[..., None]
                return (h * k).sum(1) / k.sum(1).clamp(min=1)
            a, b, c = part(-9 * torch.ones_like(du), -0.4 * torch.ones_like(du)), part(-0.4 * torch.ones_like(du), du + 0.6), part(du + 0.6, du + 6)
            z = [a, b, c, (c - a).abs(), du / 8] + ([kind.float()] if kinds else [])
            z = self.say(torch.cat(z, -1))
            return z, self.good(z)[:, 0]
    return NetEar()


# ── inside the one net ─────────────────────────────────────────────────
def digest() -> str:
    import hashlib
    return hashlib.sha1(open(FILE, "rb").read()).hexdigest()[:16]


def pack() -> dict:
    """what conductor_net's checkpoint carries (nothing with the switch off)"""
    if not ON:
        return {}
    import torch
    ck = torch.load(FILE, map_location="cpu", weights_only=False)
    return {"ear": {k: ck[k] for k in ("state", "zmu", "zsd")}}


def load(device, ck: dict | None = None):
    """The hearing, frozen, from a net's checkpoint (or the practised file). None: this net has none."""
    import torch
    q = torch.load(FILE, map_location="cpu", weights_only=False) if ck is None else ck.get("ear")
    if q is None:
        return None
    net = build()
    net.load_state_dict(q["state"])
    net.zmu, net.zsd = q["zmu"].to(device), q["zsd"].to(device)
    return net.to(device).eval().requires_grad_(False)


def hear(net, P, rows, to=None):
    """(len(rows), NCOL) float32 on P's device: what it hears in each move's join; zeros where there is none. One call for training,
    the game and the rollouts. P (B, F, 80); rows: the moves; to: which row of P each one is (None: its own)."""
    import torch
    from .join_ear import span
    out, pair, at = torch.zeros(len(rows), NCOL, device=P.device), {}, []
    for j, c in enumerate(rows):
        if c[6] in SILENT or c[0].endswith("stays)"):
            continue
        a, d = span(c[1], c[4])
        at.append((j, pair.setdefault((j if to is None else to[j], a, d), len(pair))))
    if not at:
        return out
    ps, z = list(pair), []
    with torch.no_grad():
        for q in range(0, len(ps), 64):
            p = ps[q:q + 64]
            v, s = net(cut(P[torch.tensor([x[0] for x in p], device=P.device)], [x[1] for x in p]), torch.tensor([x[2] for x in p], device=P.device))
            z.append(torch.cat([((v.float() - net.zmu) / net.zsd).clamp(-4, 4), s.float()[:, None].clamp(-4, 4)], 1))
    out[torch.tensor([j for j, _ in at], device=P.device)] = torch.cat(z)[torch.tensor([k for _, k in at], device=P.device)]
    return out


# ── practice: many blends at one landing, scored by the join teacher ───────────────────────
def gen(shard: int, landings: int, per: int = 14):
    import torch
    from . import conductor_net as CN, gpu_render as G, gpu_routes as GR, ahead as AH, gpu
    from .join_ear import span
    from .cohere import val_song
    os.makedirs(DIR, exist_ok=True)
    out, t0 = {k: [] for k in ("X", "s", "land", "dur", "kind", "val", "song")}, time.time()
    with gpu.job("net ear practice", need_mb=2500), torch.no_grad():
        net, name = CN._seam_net()
        assert type(net).__name__ == "JoinEar", name
        meta, rng = CN._meta(), random.Random(7000 + shard)
        keys = sorted(k for k in meta if k in GR.struct() and meta[k]["len"] > 90)
        n = tries = 0
        bad = {}
        while n < landings and tries < landings * 8:
            tries += 1
            k = rng.choice(keys)
            st, p = GR.struct()[k], rng.uniform(20, meta[k]["len"] - 40)
            k2 = k if rng.random() < 0.75 else rng.choice(keys)
            if val_song(k) != val_song(k2):                                     # a held-out song never meets one it learns from
                continue
            db = [float(d) for d in st["db"] if d > p + 0.3]
            t_in = GR.fight_landing(k2, rng, p if k2 == k else None, k2 != k) if rng.random() < 0.6 else \
                float(rng.choice([d for d in GR.struct()[k2]["db"] if 4 < d < meta[k2]["len"] - 35] or [0]))
            if not t_in or not db or (k2 == k and abs(t_in - p) < 6):
                continue
            tj = CN.DEC + db[0] - p
            cur = {"key": k, "t0": 0.0, "t1": 1e4, "at": p - CN.DEC}
            rows = []
            for i in range(3 * per):
                if len(rows) >= per:
                    break
                r = random.Random(100000 * shard + 1000 * n + i)
                kind = KINDS[i % len(KINDS)]
                try:
                    j = AH._short_join(dict(cur), k, t_in, tj, r.choice(list(AH._LEN.values())), r) if kind == "short" and k2 == k else \
                        GR.join(dict(cur), k, k2, t_in, tj, "dj*" if kind == "short" else kind, "lead", r)
                except Exception as e:                                          # counted and printed: never a silent hole
                    bad[repr(e)[:80]] = bad.get(repr(e)[:80], 0) + 1
                    continue
                if j is not None and j[1] - tj <= 16:
                    rows.append(j)
            if len(rows) < 4:
                continue
            P = G.render_batch([j[0] for j in rows], 30.5, chunk=32)
            sp = [span(j[0], j[1]) for j in rows]
            s = CN.seam_scores(net, P, [a for a, _ in sp], dur=[d for _, d in sp])
            out["X"].append(cut(P, [a for a, _ in sp]).cpu())
            out["s"].append(s.cpu())
            out["land"] += [shard * 1000000 + n] * len(rows)
            out["dur"] += [d for _, d in sp]
            out["kind"] += ["".join(ch for ch in j[2].split("_")[0]) for j in rows]
            out["val"] += [val_song(k)] * len(rows)
            out["song"] += [k2 != k] * len(rows)
            n += 1
            if n % 200 == 0:
                print(f"{n} landings, {len(out['land'])} blends, {time.time() - t0:.0f}s", flush=True)
    out["X"], out["s"] = torch.cat(out["X"]), torch.cat(out["s"])
    torch.save(out, os.path.join(DIR, f"{shard}.pt"))
    print("saved", shard, n, "landings", len(out["land"]), "blends; could not be built:", bad, flush=True)


def data():
    import torch
    S = [torch.load(f, weights_only=False) for f in sorted(glob.glob(os.path.join(DIR, "[0-9]*.pt")))]
    kinds = sorted({k for q in S for k in q["kind"]})
    R = {"X": torch.cat([q["X"] for q in S]), "s": torch.cat([q["s"] for q in S]).float().cuda(), "names": kinds}
    R["kind"] = torch.eye(len(kinds), device="cuda")[[kinds.index(k) for q in S for k in q["kind"]]]
    R["dur"] = torch.tensor([d for q in S for d in q["dur"]], device="cuda").float()
    land = np.array([l for q in S for l in q["land"]])
    R["land"] = torch.tensor(np.unique(land, return_inverse=True)[1], device="cuda")
    R["val"] = torch.tensor([v for q in S for v in q["val"]], device="cuda")
    R["song"] = torch.tensor([v for q in S for v in q["song"]], device="cuda")
    return R


def marks(p, s, land):
    """within one landing: how often the better of two is put first (pairs clearly apart), and what its pick sounds like"""
    import torch
    o = torch.argsort(land, stable=True)
    p, s, land = p[o].cpu().numpy(), s[o].cpu().numpy(), land[o].cpu().numpy()
    cuts = np.flatnonzero(np.diff(land)) + 1
    right, r, pick, best, mean = [], [], [], [], []
    for a, b in zip(np.split(p, cuts), np.split(s, cuts)):
        i, j = np.triu_indices(len(a), 1)
        far = np.abs(b[i] - b[j]) > 0.05
        right += list(((a[i] > a[j]) == (b[i] > b[j]))[far])
        if a.std() > 0 and b.std() > 0:
            r.append(np.corrcoef(a, b)[0, 1])
        pick.append(b[a.argmax()]), best.append(b.max()), mean.append(b.mean())
    g = lambda v: round(float(np.mean(v)), 3)
    return {"better of two first": g(right), "follows the teacher (r)": g(r), "its pick": g(pick), "best there": g(best), "any": g(mean),
            "share of the possible gain": round(float((np.mean(pick) - np.mean(mean)) / (np.mean(best) - np.mean(mean))), 3), "landings": len(pick)}


def fit(R, rough: bool, steps: int, n: int = 40, seed: int = 0, save: str | None = None):
    """n landings a step: the score itself + the better of two at one landing. All on the GPU."""
    import torch
    torch.manual_seed(seed)
    net = build(rough, len(R["names"]) if rough else 0).cuda()
    mu, sd = R["s"][~R["val"]].mean(), R["s"][~R["val"]].std()
    y = (R["s"] - mu) / sd
    order = torch.argsort(R["land"], stable=True)
    cnt = torch.bincount(R["land"])
    first = torch.cumsum(cnt, 0) - cnt
    tr = torch.unique(R["land"][~R["val"]])
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05)
    lr = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.1)
    va = torch.nonzero(R["val"])[:, 0]

    def ask(ix):
        net.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            o = torch.cat([net(R["X"][q.cpu()].cuda(), R["dur"][q], R["kind"][q] if rough else None)[1].float() for q in ix.split(256)])
        net.train()
        return o
    best, keep, t0 = -9, None, time.time()
    for k in range(steps):
        l = tr[torch.randint(len(tr), (n,), device="cuda")]
        c = 8                                                                   # draws a landing (with repeats where it has fewer)
        ix = order[(first[l][:, None] + (torch.rand(n, c, device="cuda") * cnt[l][:, None]).long())].reshape(-1)
        X = R["X"][ix.cpu()].cuda()                                             # (12,000 landings are 9 GB: they wait in system RAM)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = net(X, R["dur"][ix], R["kind"][ix] if rough else None)[1]
        o, t = o.float().view(n, c), y[ix].view(n, c)
        dt, do = t[:, :, None] - t[:, None], o[:, :, None] - o[:, None]
        loss = torch.nn.functional.smooth_l1_loss(o, t) + (torch.nn.functional.softplus(-do * dt.sign()) * dt.abs().clamp(max=2)).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(), lr.step()
        if (k + 1) % max(200, steps // 10) == 0:
            m = marks(ask(va), R["s"][va], R["land"][va])
            print(("rough " if rough else "full  ") + f"{k + 1:5d} loss {loss.item():.3f} {time.time() - t0:4.0f}s | {m}", flush=True)
            if m["share of the possible gain"] > best:
                best, keep = m["share of the possible gain"], {a: b.detach().clone() for a, b in net.state_dict().items()}
    net.load_state_dict(keep)
    p = ask(va)
    if save:
        with torch.no_grad():                                                   # its answers' own scale, on what it learned from
            q = torch.nonzero(~R["val"])[:, 0]
            q = q[torch.randperm(len(q), device="cuda")[:4096]]
            net.eval()
            z = torch.cat([net(R["X"][i.cpu()].cuda(), R["dur"][i])[0].float() for i in q.split(256)])
        torch.save({"state": {a: b.cpu() for a, b in keep.items()}, "mu": float(mu), "sd": float(sd), "zmu": z.mean(0).cpu(), "zsd": (z.std(0) + 1e-3).cpu()}, save)
    return net, p, sum(q.numel() for q in net.parameters())


def test(steps: int = 3000):
    import torch
    from . import gpu
    with gpu.job("net ear test", need_mb=6000):
        R = data()
        va = torch.nonzero(R["val"])[:, 0]
        rep = {"blends": len(R["s"]), "landings": int(R["land"].max()) + 1, "blends of songs never learned from": len(va)}
        print(rep, R["names"], flush=True)
        kind = R["kind"].float()                                                # knowing the type and nothing else
        tr = ~R["val"]
        by = (kind[tr].T @ R["s"][tr]) / kind[tr].sum(0).clamp(min=1)
        rep["the type alone"] = marks(kind[va] @ by, R["s"][va], R["land"][va])
        for rough in (True, False):
            net, p, size = fit(R, rough, steps, save=None if rough else os.path.join(DIR, "ear.pt"))
            nm = "rough numbers + type (as now)" if rough else "full hearing"
            rep[nm] = {"weights": size, **marks(p, R["s"][va], R["land"][va])}
            for w, q in (("in a song", ~R["song"][va]), ("between songs", R["song"][va])):
                rep[nm][w] = marks(p[q], R["s"][va][q], R["land"][va][q])["share of the possible gain"]
        x, d = R["X"][:160].cuda(), R["dur"][:160]
        net.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(3):
                torch.cuda.synchronize(); t = time.time(); net(x, d); torch.cuda.synchronize()
        rep["160 options heard in, ms"] = round((time.time() - t) * 1000, 1)
    json.dump(rep, open(os.path.join(DIR, "test.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    gen(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "gen" else test(int(sys.argv[2]) if len(sys.argv) > 2 else 3000)
