"""The join teacher that keeps to what it can prove (2026-12-25). Training only, never shipped.

Every teacher before it had learned the user's ratings by heart: right on 95 % of those, on 60 % of new ones (SeamNet: 52 %). Here
the listening is learned without a single rating (cohere.py HEAR: sound like MERT hears it, find joins, whole or broken), and the
ratings only fit a small layer on top: grades and side-by-side choices together, each set's own offset (the moment, the songs)
explained away, so what is left is the join. Every number reported is for songs left out of that fit.

  python -m conductor.nn.join_ear fit TRY [TRY ...]     -> models/join_ear.pt + cache/nn/join_ear.json
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np

from . import cohere as C                                                                    # noqa: E402
C.HEAR = True                                  # its networks have the MERT layer, whoever imported cohere first
from .seam import HERE, OUT                                                                  # noqa: E402

MODEL, REPORT = os.path.join(HERE, "models", "join_ear.pt"), os.path.join(OUT, "join_ear.json")
SETS = os.path.join(OUT, "joinset.json")
# Set 2026-12-25 01:20, before h4 and h5 were heard. The user agrees with themself on 71 % of repeated choices (99 of 140), so 0.80 on
# single ratings (the marks of the evening before) is out of reach for anything; these ask for clearly better than what the net has now.
MARKS = {"same music, good above bad": 0.65, "same music, better one of two": 0.60, "better than SeamNet on clips neither saw, by": 0.10,
         "2026-12-24, fine blends above bad": 0.60, "on the beat above off the beat, unheard songs": 0.75}
LAM, OFFSET, PAIRS, OTHER, WIDTH = 4.0, 0.5, 1.0, 0.5, 2.0
BEAT = float(os.environ.get("CONDUCTOR_JOIN_BEAT", "0.5"))       # how freely the fit may use the beat listener (beat_ear.py), 0: not at all
BROKEN, NB = float(os.environ.get("CONDUCTOR_JOIN_BROKEN", "0.3")), 500   # the game's blend above the same one off the beat: known without anyone rating it


def listen(net, x, ok, d):
    """net input -> what it hears before, in and after the join (n, 768)"""
    import torch
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        h = net(x, ok, True)[3]
    h = h.float()
    t = (torch.arange(h.shape[1], device="cuda")[None] * 8 + 4 - C.J) / C.FPS
    live = ok[:, 4::8]
    d = torch.as_tensor(d, device="cuda", dtype=torch.float32).reshape(-1, 1).clamp(0, 14)

    def sp(a, b):
        k = ((t >= a) & (t < b) & live).float()[..., None]
        return (h * k).sum(1) / k.sum(1).clamp(min=1)
    a, b, c = sp(-5, -.4), sp(-.4, d + .6), sp(d + .6, d + 5.5)
    return torch.cat([b - (a + c) / 2, (c - a).abs(), b], 1)


def from_power(P, ok):
    import torch
    x = torch.log(P + C.EPS)
    m = ok[:, None].float()
    return ((x - (x * m).sum((1, 2), keepdim=True) / (m.sum((1, 2), keepdim=True) * C.N_MELS).clamp(min=1)) * m)[:, None], ok


def span(tl, ct: float):
    """Where a join in a timeline begins and how long it lasts: from the first sound of what comes in to the last of what it replaces
    (an insert: its own length). The net's own seam list only knows where it lands."""
    s0 = min(tl, key=lambda s: s["t0"])
    goes_on = lambda s: s["key"] == s0["key"] and abs(s["at"] - s0["at"] - (s["t0"] - s0["t0"])) < 0.06       # the song simply playing on
    base = [s for s in tl if goes_on(s)]
    new = [s for s in tl if not goes_on(s)]
    if not new:
        return float(ct), 0.0
    a = min(s["t0"] - (s.get("fade_in") or 0.0) for s in new)
    b = max([s["t1"] + (s.get("fade_out") or 0.0) for s in base] or [a])
    if b > 1000:                                                                             # it plays on under what comes in: an insert
        b = max([s["t1"] + (s.get("fade_out") or 0.0) for s in new if s["t1"] < 1000] or [a])
    return float(a), float(min(max(b - a, 0.0), 14.0))


class JoinEar:
    def __init__(self, ck):
        from . import beat_ear as BE
        self.beat = []
        for st in ck.get("beat") or []:
            n = BE.build().cuda()
            n.load_state_dict(st)
            self.beat.append(n.eval())
        self.bm = ck.get("beat scale")
        self.nets = []
        for q in ck["nets"]:
            net = C.build().cuda()
            net.load_state_dict(q["state"])
            self.nets.append((net.eval(), q["mu"].cuda(), q["sd"].cuda(), q["Z"].cuda()))
        self.c = ck["c"].cuda()

    def hear(self, P, ok, d):
        import torch
        P0, ok0 = P, ok
        x, ok = from_power(P, ok)
        k = 0
        for net, mu, sd, Z in self.nets:
            z = ((listen(net, x, ok, d) - mu) / sd).clamp(-4, 4)
            k = k + torch.exp(-torch.cdist(z, Z) ** 2 / Z.shape[1] / WIDTH)
        k = k / len(self.nets)
        if self.beat:
            mu, sd, bz, w = self.bm
            k = k + w * scale(beats(self.beat, P0, ok0), mu, sd)[:, None] @ bz.cuda()[None]
        return k @ self.c

    def score(self, P, ct, dur=None, n=64):
        """dur: how long each join lasts, first seam to last (s). Without it half of what it knows is lost."""
        import torch
        dur = [4.0] * len(ct) if dur is None else dur
        out = []
        for k in range(0, len(ct), n):
            x, ok = C.windows(P[k:k + n], ct[k:k + n])
            out.append(self.hear(x, ok, dur[k:k + n]))
        return torch.cat(out)


def beats(nets, P, ok):
    """how much on the beat, by all the beat listeners: power windows (b, 80, W) -> (b)"""
    from . import beat_ear as BE
    return sum(BE.score(n, P, ok) for n in nets) / len(nets)


def scale(v, mu, sd):
    return ((v - mu) / sd).clamp(-3, 3)


def usable() -> bool:
    try:
        return bool(json.load(open(REPORT, encoding="utf-8"))["pass"]) and os.path.exists(MODEL)
    except (OSError, ValueError, KeyError):
        return False


def load(path=MODEL):
    import torch
    return JoinEar(torch.load(path, map_location="cpu", weights_only=False))


def data():
    import torch
    J = json.load(open(SETS, encoding="utf-8"))
    D, w = J["rows"], np.array([r["what"] for r in J["rows"]])
    keep = np.isin(w, ("how", "what", "ear blend", "ear own"))
    Q = torch.load(os.path.join(OUT, "join_mel.pt"), map_location="cpu", weights_only=False)
    new = np.cumsum(keep) - 1
    D = [r for r, k in zip(D, keep) if k]
    P = np.array([(new[i], new[j], q == "how") for i, j, q in J["pairs"]])
    y = np.array([np.nan if r["y"] is None else r["y"] for r in D])
    fold = np.array([int(hashlib.md5("|".join(sorted(map(str, r["songs"]))).encode()).hexdigest(), 16) % 10 for r in D])
    return {"D": D, "what": w[keep], "P": P, "y": y, "fold": fold, "mel": Q["mel"][torch.tensor(keep)], "len": np.array(Q["len"])[keep],
            "set": np.array([r["set"] for r in D]), "t0": np.array([r["t0"] for r in D], np.float32),
            "d": np.array([r["t1"] - r["t0"] for r in D], np.float32)}


def heard(net, S, beat=None):
    import torch
    out = []
    for i in range(0, len(S["y"]), 64):
        q = slice(i, i + 64)
        c = torch.round(torch.tensor(S["t0"][q]).cuda() * C.FPS).long()
        ix = c[:, None] - C.J + torch.arange(C.W, device="cuda")[None]
        ok = (ix >= 0) & (ix < torch.tensor(S["len"][q]).cuda()[:, None])
        p = S["mel"][q].cuda().float().square().gather(2, ix.clamp(0, S["mel"].shape[2] - 1)[:, None].expand(-1, C.N_MELS, -1))
        out.append(beats(beat, p, ok) if beat else listen(net, *from_power(p, ok), S["d"][q]))
    return torch.cat(out)


def off_beat(val, most=None):
    """(played, broken) windows of the net's own blends in the renderer's spectrograms -> x, frames that exist, kinds"""
    import glob
    import torch
    X, O, K, D = [], [], [], []
    for f in sorted(glob.glob(os.path.join(OUT, "joins_broken2", "*.pt"))):
        d = torch.load(f, map_location="cpu", weights_only=False)
        i = [n for n, q in enumerate(d["meta"]) if C.val_song(q[0]) == val]
        t = torch.arange(C.W)[None]
        X.append(d["x"][i][..., :C.W].clone())
        O.append((t >= torch.tensor([d["meta"][n][3] for n in i])[:, None]) & (t < torch.tensor([d["meta"][n][4] for n in i])[:, None]))
        K += [d["meta"][n][1] for n in i]
        D += [d["meta"][n][5] for n in i]
    X, O, K, D = torch.cat(X), torch.cat(O), np.array(K), np.array(D, np.float32)
    if most:
        q = torch.randperm(len(X), generator=torch.Generator().manual_seed(5))[:most]
        X, O, K, D = X[q], O[q], K[q.numpy()], D[q.numpy()]
    return X, O, K, D


def hear_off(net, X, O, D, beat=None):
    import torch
    out = [[], []]
    for k in range(0, len(X), 48):
        d = D[k:k + 48]
        for v in (0, 1):
            p = (torch.exp(X[k:k + 48, v].cuda().float() * C.Q1 - C.Q0) - C.EPS).clamp(min=0)
            out[v].append(beats(beat, p, O[k:k + 48].cuda()) if beat else listen(net, *from_power(p, O[k:k + 48].cuda()), d))
    return torch.cat(out[0] + out[1])


def norm(F, tr):
    mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
    return mu, sd, ((F - mu) / sd).clamp(-4, 4)


def solve(S, Fs, tr, Bs, bt=None):
    """-> per listener (mu, sd, Z of the rows in tr and the off-beat pairs), and one weight a row"""
    import torch
    ti = torch.tensor(tr).cuda()
    nb = len(Bs[0]) // 2
    N, K, keep = len(tr) + 2 * nb, 0, []
    for F, B in zip(Fs, Bs):
        mu, sd, Z = norm(F, ti)
        Z = torch.cat([Z[ti], ((B - mu) / sd).clamp(-4, 4)])
        keep.append((mu, sd, Z))
        K = K + torch.exp(-torch.cdist(Z, Z) ** 2 / Z.shape[1] / WIDTH) / len(Fs)
    if bt is not None:
        z = torch.cat([bt[0][ti], bt[1]])
        K = K + BEAT * z[:, None] * z[None]
    at = -np.ones(len(S["y"]), int)
    at[tr] = np.arange(len(tr))
    how = S["what"][tr] == "how"
    r = np.where(~np.isnan(S["y"][tr]))[0]
    p = S["P"][(at[S["P"][:, 0]] >= 0) & (at[S["P"][:, 1]] >= 0)]
    up, lo = np.r_[at[p[:, 0]], len(tr) + np.arange(nb)], np.r_[at[p[:, 1]], len(tr) + nb + np.arange(nb)]
    A = torch.zeros(len(r) + len(up), N, device="cuda")
    A[torch.arange(len(r)), torch.tensor(r)] = 1.0
    ix = torch.arange(len(r), len(r) + len(up))
    A[ix, torch.tensor(up)] = 1.0
    A[ix, torch.tensor(lo)] = -1.0
    wt = torch.tensor(np.r_[np.where(how[r], 1.0, OTHER), PAIRS * np.where(p[:, 2] > 0, 1.0, OTHER), np.full(nb, BROKEN)], dtype=torch.float32).cuda()
    yr = torch.tensor(S["y"][tr][r], dtype=torch.float32).cuda()
    b = torch.cat([yr - (yr * wt[:len(r)]).sum() / wt[:len(r)].sum(), torch.full((len(up),), 0.6, device="cuda")])
    s = torch.cat([torch.tensor(S["set"][tr]), torch.arange(-1, -nb - 1, -1).repeat(2)]).cuda()
    same = (s[:, None] == s[None]).float()
    return keep, A.T @ torch.linalg.solve(A @ (K + OFFSET * same) @ A.T + torch.diag(LAM / wt), b)


def ask(Fs, keep, c, te, z=None, zt=None):
    import torch
    k = 0
    for F, (mu, sd, Z) in zip(Fs, keep):
        k = k + torch.exp(-torch.cdist(((F[te] - mu) / sd).clamp(-4, 4), Z) ** 2 / Z.shape[1] / WIDTH) / len(Fs)
    if z is not None:
        k = k + BEAT * z[te][:, None] * zt[None]
    return (k @ c).cpu().numpy()


def left_out(S, Fs, Bs, bt=None):
    """Every clip scored by a fit that never saw its songs; the ratings of 2026-12-24 by one that saw none of them."""
    import torch
    s, ear = np.zeros(len(S["y"])), np.char.startswith(S["what"], "ear")
    for f in range(11):
        te = np.where((S["fold"] == f) & ~ear)[0] if f < 10 else np.where(ear)[0]
        tr = np.where((S["fold"] != f) & ~ear)[0]
        keep, c = solve(S, Fs, tr, Bs, bt)
        s[te] = ask(Fs, keep, c, torch.tensor(te).cuda(), *(() if bt is None else (bt[0], torch.cat([bt[0][torch.tensor(tr).cuda()], bt[1]]))))
    return s


def marks(S, s, part=None):
    y, w, P = S["y"], S["what"], S["P"]
    k = np.ones(len(y), bool) if part is None else part
    rng, o = np.random.default_rng(1), {}
    for wh in ("how", "what"):
        g, b = np.where((w == wh) & k & (y > .5))[0], np.where((w == wh) & k & (y < .5))[0]
        p = P[(P[:, 2] == (wh == "how")) & k[P[:, 0]] & k[P[:, 1]]]
        v = [C._auc(s[rng.choice(g, len(g))], s[rng.choice(b, len(b))]) for _ in range(300)]
        o[{"how": "same music", "what": "other music"}[wh]] = {"good above bad": C._auc(s[g], s[b]), "95 %": [round(float(q), 3) for q in np.percentile(v, [2.5, 97.5])],
                                                              "better one of two": round(float((s[p[:, 0]] > s[p[:, 1]]).mean()), 3), "n": [len(g), len(b), len(p)]}
    e, own = w == "ear blend", w == "ear own"
    o["2026-12-24"] = {"fine blends above bad": C._auc(s[e & (y == 1)], s[e & (y == 0)]), "good above bad": C._auc(s[(e | own) & (y == 1)], s[e & (y == 0)])}
    return o


def rough(p, b, K):
    r = p - b
    return {"as played above broken": round(float((r > 0).mean()), 3), **{q: round(float((r[K == q] > 0).mean()), 3) for q in np.unique(K)}, "n": len(r)}


def fit(names):
    import torch
    from . import beat_ear as BE
    bn = [n for n in names if n.startswith("beat_")]
    names = [n for n in names if n not in bn]
    beat = [BE.load(os.path.join(OUT, "tries", n + ".pt")) for n in bn]
    S, nets = data(), [C.load(C._try(n)) for n in names]
    Fs = [heard(n, S) for n in nets]
    X, O, _K, Dt = off_beat(False, NB)
    Bs = [hear_off(n, X, O, Dt) for n in nets]
    XV, OV, KV, DV = off_beat(True)                                                              # songs no listener learned from
    Bv = [hear_off(n, XV, OV, DV) for n in nets]
    bt = bv = None
    if beat:                                                                                     # its scale is that of the examples nobody rated
        q, qv = hear_off(None, X, O, Dt, beat), hear_off(None, XV, OV, DV, beat)
        mu, sd = q.mean(), q.std()
        bt, bv = (scale(heard(None, S, beat), mu, sd), scale(q, mu, sd)), scale(qv, mu, sd)
    s = left_out(S, Fs, Bs, bt)
    part = np.load(os.path.join(HERE, "cache", "tmp", "n31", "part.npy"))
    w = np.array([r["what"] for r in json.load(open(SETS, encoding="utf-8"))["rows"]])
    un = np.isin(part[np.isin(w, ("how", "what", "ear blend", "ear own"))], ("val", "test"))
    old = torch.load(os.path.join(OUT, "join_mel.pt"), map_location="cpu", weights_only=False)["z"]["SeamNet"][0][np.isin(w, ("how", "what", "ear blend", "ear own"))]
    rep = {"tries": names + bn, "songs left out": marks(S, s), "clips SeamNet never saw": marks(S, s, un), "SeamNet there": marks(S, old, un)}
    keep, c = solve(S, Fs, np.arange(len(S["y"])), Bs, bt)                                            # the teacher itself: all ratings, tonight's too
    ck = {"nets": [{"state": {k: v.cpu() for k, v in n.state_dict().items()}, "mu": m.cpu(), "sd": d.cpu(), "Z": z.cpu()} for n, (m, d, z) in zip(nets, keep)],
          "c": c.cpu(), "tries": names + bn, "beat": [{k: v.cpu() for k, v in n.state_dict().items()} for n in beat],
          "beat scale": (mu, sd, torch.cat(bt).cpu(), BEAT) if beat else None}
    torch.save(ck, MODEL + ".tmp")
    os.replace(MODEL + ".tmp", MODEL)
    v = ask(Bv, keep, c, slice(None), *(() if bt is None else (bv, torch.cat(bt))))
    if beat:
        rep["the beat listener alone"] = rough(*(lambda b: (b[:len(KV)], b[len(KV):]))(bv.cpu().numpy()), KV)
        rep["beat listener on the ratings"] = marks(S, bt[0].cpu().numpy())
    rep["broken joins"] = rough(v[:len(KV)], v[len(KV):], KV)
    a, u, o = rep["songs left out"], rep["clips SeamNet never saw"]["same music"], rep["SeamNet there"]["same music"]
    got = [a["same music"]["good above bad"], a["same music"]["better one of two"], min(u[q] - o[q] for q in ("good above bad", "better one of two")),
           a["2026-12-24"]["fine blends above bad"], rep["broken joins"]["as played above broken"]]
    rep["marks"] = {k: [round(float(g), 3), v] for (k, v), g in zip(MARKS.items(), got)}
    rep["pass"] = bool(all(g >= v for g, v in zip(got, MARKS.values())))
    json.dump(rep, open(REPORT, "w", encoding="utf-8"), indent=1)
    print(json.dumps(rep, indent=1), flush=True)
    return rep


if __name__ == "__main__":
    from .gpu import job
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    with job("join ear", need_mb=2000):
        fit(sys.argv[2:])
