"""SURF for the judge (plan stage R4, docs/self_training_plan.md). Training-only.

Park et al., ICLR 2022 (arXiv 2203.10050): with few human labels, grow the reward model with
  (a) pseudo-labels: unlabeled pairs the current model is confident about become training pairs;
  (b) temporal cropping: train on random sub-windows of each example.

Here the unlabeled pairs are moves rendered on recorded missions (never rated): for each decision, pairs of
candidate moves that every member of the judge ensemble orders the same way, by at least a margin.
Evaluated with the same 5-fold judge bench as R0-R3: in each fold, the ensemble that labels the pool was trained
only on that fold's training moments, so the held-out ratings stay unseen.

  pool        render the unlabeled pool (judge inputs incl. MERT-student hearing)  -> cache/nn/surf_pool.pt
  bench       5-fold: R3 ensemble -> pseudo-labels -> retrain with them (+ crops)   -> judge_bench.jsonl

  python -m conductor.nn.surf pool [moments] | bench [margin] [w_pseudo] [crop 0|1]
"""
from __future__ import annotations

import json
import os
import random
import sys
import time

import numpy as np

from .seam import HERE
from .decisions import TMAX, TICK, _action

POOL = os.path.join(HERE, "cache", "nn", "surf_pool.pt")


def pool(n_moments: int = 2000, k_songs: int = 5, seed: int = 0) -> dict:
    """Unlabeled candidates on recorded missions, in the judge's input layout: game (18) + action (31) + heard (6)
    + MERT student (48) per 0.4 s tick. Stored fp16 on the CPU."""
    import torch
    from . import conductor_net as CN
    from . import gpu_render as G
    from . import selftrain as ST
    from .mert_student import load_student, _logmel_ticks, SUB
    from .gpu import release
    polite = CN.parsec_running()
    if polite:
        G.MAX_SONGS = 120
    miss = ST.missions(None)
    real = CN.dense_moments(miss, 2.0)
    rng = random.Random(seed)
    real = rng.sample(real, min(n_moments, len(real)))
    cands = [CN.candidates(m, k_songs, rng) for m in real]
    A = len(cands[0])
    cal = torch.tensor(ST._calib()).cuda()
    net, xmu, xsd = load_student()
    X = torch.zeros(len(real), A, TMAX, 18 + 31 + 6 + 48, dtype=torch.float16)
    M = torch.zeros(len(real), TMAX, dtype=torch.bool)
    t0 = time.time()
    ch = 4 if polite else 8
    for c0 in range(0, len(real), ch):
        part = list(range(c0, min(len(real), c0 + ch)))
        fl = [c for i in part for c in cands[i]]
        P = G.render_batch([c[1] for c in fl], 30.5, chunk=32 if polite else 128)      # (B, F, 80) power
        H = G.features_batch(P, TMAX)
        H[..., :5] = H[..., :5] * cal[:, 0] + cal[:, 1]
        nt = int(30.5 / TICK)
        with torch.no_grad():
            lm = torch.stack([_logmel_ticks(p.T, nt) for p in P])                       # (B, 80, nt*SUB)
            lm = torch.nn.functional.pad(lm, (0, (TMAX - nt) * SUB), value=float(np.log(1e-4)))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                Sf = net((lm - xmu) / xsd).float()                                      # (B, TMAX, 48)
        del P, lm
        T = torch.tensor([real[i]["T"] for i in part], device="cuda")
        live = (torch.arange(TMAX, device="cuda")[None] < T[:, None])
        liveB = live.repeat_interleave(A, 0)
        H[..., 5] = liveB.float()
        H[..., :5] *= liveB[..., None].float()
        Sf *= liveB[..., None].float()
        act = torch.tensor(np.stack([_action(c[2], c[3], "", TMAX) for c in fl])).cuda()
        game = torch.tensor(np.stack([real[i]["game"] for i in part])).cuda().repeat_interleave(A, 0)
        X[c0:c0 + len(part)] = torch.cat([game, act, H, Sf], -1).view(len(part), A, TMAX, -1).half().cpu()
        M[c0:c0 + len(part)] = live.cpu()
        if polite:
            torch.cuda.synchronize()
            time.sleep(0.05)
        if c0 % 200 == 0:
            print(f"{c0}/{len(real)} moments, {time.time() - t0:.0f}s", flush=True)
    del net
    release(G)
    torch.save({"x": X, "mask": M, "src": [m["src"] for m in real], "names": [[c[0] for c in cs] for cs in cands]}, POOL)
    return {"moments": len(real), "moves each": A, "shape": list(X.shape), "secs": round(time.time() - t0)}


def bench(margin: float = 1.0, w_pseudo: float = 0.5, crop: bool = True, seeds: int = 5, folds: int = 5,
          pairs_per_moment: int = 6) -> dict:
    """R4 on the judge bench. Per fold: the R3 ensemble (R1 transitions + R2 student) is trained on the fold's
    training moments, labels the unlabeled pool where all members agree by >= margin (in judge-score sd units),
    then a fresh ensemble trains on ratings + transitions + pseudo-labels (+ temporal crops) and is scored."""
    import torch
    from . import transition_test as TT
    from .decisions import DATA, _fit, _metrics
    from .mert_student import FEATS
    from .judge_bench import LOG
    t0 = time.time()
    D = torch.load(DATA, weights_only=False)
    SF = torch.load(FEATS, weights_only=False)
    D = dict(D, x=torch.cat([D["x"], SF["moments"].float() * D["mask"][..., None]], -1))
    Q = torch.load(TT.ITEMS, weights_only=False)
    Qx = torch.cat([Q["x"], SF["transitions"].float()], -1)
    Qm = torch.zeros(len(Qx), TMAX, dtype=torch.bool)
    Qm[:, :TT.T_LIVE] = True
    q_tr, q_te = TT.set_pairs(Q["sets"], "train"), TT.set_pairs(Q["sets"], "test")
    Pl = torch.load(POOL, weights_only=False)
    Px, Pm = Pl["x"], Pl["mask"]                                   # (N, A, TMAX, F), (N, TMAX)
    N, A = Px.shape[:2]
    mids = sorted(set(D["moment"]))
    random.Random(42).shuffle(mids)
    fold = {mm: k % folds for k, mm in enumerate(mids)}
    s = np.zeros(len(D["y"]))
    qs = np.zeros(len(Qx))
    n_pl = []
    for f in range(folds):
        tr = [i for i, mm in enumerate(D["moment"]) if fold[mm] != f]
        te = [i for i, mm in enumerate(D["moment"]) if fold[mm] == f]
        # 1. teacher ensemble for this fold scores the pool
        sc = torch.zeros(seeds, N, A)
        for sd_ in range(seeds):
            model, mu, sd = _fit(D, tr, seed=sd_, extra=(Qx, Qm, q_tr, 0.5))
            with torch.no_grad():
                for i in range(0, N, 16):
                    xb = Px[i:i + 16].cuda().float()
                    mb = Pm[i:i + 16].cuda()[:, None].expand(-1, A, -1).reshape(-1, TMAX)
                    xb = (xb.reshape(-1, TMAX, xb.shape[-1]) - mu) / sd * mb[..., None]
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        sc[sd_, i:i + 16] = model(xb, mb)[0].float().view(-1, A).cpu()
            del model
        z = (sc - sc.mean(2, keepdim=True)) / (sc.std() + 1e-6)                        # per member, within moment
        # 2. confident pairs: every member says a > b by >= margin; a few per moment
        g = torch.Generator().manual_seed(f)
        pl = []
        for n in range(N):
            d = z[:, n, :, None] - z[:, n, None, :]                                     # (seeds, A, A)
            ok = (d.min(0).values >= margin).nonzero()
            if len(ok):
                pick = ok[torch.randperm(len(ok), generator=g)[:pairs_per_moment]]
                pl += [(n * A + int(a), n * A + int(b)) for a, b in pick]
        n_pl.append(len(pl))
        # extra items = transition items + the pool items used by pseudo-pairs
        used = sorted({i for p in pl for i in p})
        remap = {i: len(Qx) + k for k, i in enumerate(used)}
        ux = Px.view(N * A, TMAX, -1)[used].float()
        um = Pm[[i // A for i in used]]
        ex_x, ex_m = torch.cat([Qx, ux]), torch.cat([Qm, um])
        ex_p = [(a, b, 1.0) for a, b in q_tr] + [(remap[a], remap[b], w_pseudo / 0.5) for a, b in pl]
        # 3. student ensemble on ratings + transitions + pseudo-labels (+ crops), scored on the held-out fold
        for sd_ in range(seeds):
            model, mu, sd = _fit(D, tr, seed=100 + sd_, extra=(ex_x, ex_m, ex_p, 0.5), crop=crop)
            with torch.no_grad():
                x, m = D["x"][te].cuda(), D["mask"][te].cuda()
                s[te] += model((x - mu) / sd * m[..., None], m)[0].float().cpu().numpy() / seeds
                xq, mq = Qx.cuda(), Qm.cuda()
                qs += model((xq - mu) / sd * mq[..., None], mq)[0].float().cpu().numpy() / (seeds * folds)
            del model
        print(f"fold {f + 1}/{folds}: {len(pl)} pseudo-pairs", flush=True)
    mom = _metrics(D, list(range(len(D["y"]))), s)
    qa = lambda pr: round(float(np.mean([1.0 if qs[a] > qs[b] else 0.5 if qs[a] == qs[b] else 0.0 for a, b in pr])), 3)
    rep = {"name": f"R4 SURF margin {margin} w {w_pseudo} crop {int(crop)}", "when": time.strftime("%Y-%m-%d %H:%M"),
           "folds": folds, "seeds": seeds, "w_trans": 0.5, "student": True, "pseudo-pairs per fold": n_pl,
           "moments: pairs ordered like you": mom["within-moment pairs ranked like you"],
           "moments: #1 pick rated Good/Close": mom["its #1 pick is one you rated Good/Close"],
           "moments: Good vs Bad AUC": mom["Good vs Bad AUC"], "moment pairs n": mom["pairs n"],
           "transitions test half: pairs ordered like you": qa(q_te), "transition test pairs n": len(q_te),
           "transitions train half (seen if w_trans > 0)": qa(q_tr), "secs": round(time.time() - t0, 1)}
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rep) + "\n")
    return rep


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    a = sys.argv[1:]
    from .gpu import job
    if a and a[0] == "pool":
        with job("surf pool", need_mb=5000):
            r = pool(int(a[1]) if len(a) > 1 else 2000)
    else:
        with job("surf bench", need_mb=3000):
            r = bench(margin=float(a[1]) if len(a) > 1 else 1.0, w_pseudo=float(a[2]) if len(a) > 2 else 0.5,
                      crop=(a[3] != "0") if len(a) > 3 else True)
    print(json.dumps(r, indent=1))
