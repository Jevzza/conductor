"""Paired gate (2026-12-10). Is net B really better than net A on the held-out ratings, or just luckier?

The gate is small (about 40 rated moments, 119 Good/Bad pairs, plus 646 transition test pairs), so one net's score
moves +-0.03 by chance. Both nets are scored on exactly the same pairs; only the pairs where they DISAGREE carry
information. A bootstrap over rated moments / transition sets (pairs from one moment move together) gives the chance
that B beats A on the pooled pairs.

  python -m conductor.nn.gate_compare A.pt B.pt        -> cache/nn/gate_compare.json (appends)
"""
from __future__ import annotations

import json
import os
import random
import sys

import numpy as np

from .seam import HERE

OUT = os.path.join(HERE, "cache", "nn", "gate_compare.jsonl")


def gate_pairs(gate_frac: float = 0.3):
    """The gate exactly as conductor_net.run picks it: [(moment group, better idx, worse idx)] over decisions.pt, and
    [(set group, better, worse)] over the transition test half."""
    import torch
    from .decisions import DATA
    from . import transition_test as TT
    D = torch.load(DATA, weights_only=False)
    y = D["y"].numpy()
    by = {}
    for i, mo in enumerate(D["moment"]):
        by.setdefault(mo, []).append(i)
    gate_all = sorted(mo for mo, ids in by.items() if len(ids) >= 2 and np.ptp(y[ids]) > 0.1)
    random.Random(17).shuffle(gate_all)
    gate = gate_all[: int(len(gate_all) * gate_frac)]
    mp = [(g, a, b) for g, mo in enumerate(gate) for a in by[mo] for b in by[mo] if y[a] > y[b] + 0.3]
    Q = torch.load(TT.ITEMS, weights_only=False)
    tp = []
    for i, s in enumerate(Q["sets"]):
        if TT.half(i) != "test":
            continue
        ids, v = s["ids"], s["best"]
        pr = [(ids[v], ids[j]) for j in range(len(ids)) if j != v]
        if s["kind"] == "quad" and s.get("worst") is not None:
            pr += [(ids[j], ids[s["worst"]]) for j in range(len(ids)) if j not in (v, s["worst"])]
        tp += [(10_000 + i, a, b) for a, b in pr]
    return D, Q, mp, tp


def scores(path, D, Q):
    """The net's score of every rated moment option and every transition clip, as gate_now computes them."""
    import torch
    from .conductor_net import conductor_net, _rated_match, DEC
    NG = 18                                           # game inputs (as shadow.py, transition_test)
    from .decisions import TMAX, TICK
    from . import transition_test as TT
    ck = torch.load(path, map_location="cuda", weights_only=False)
    ne = ck.get("ne", 5)
    net = conductor_net(ck["F"], ne=ne).cuda()
    net.load_state_dict(ck["state"], strict=False)
    net.eval()
    mu, sd = ck["mu"].cuda(), ck["sd"].cuda()
    past = torch.ones(TMAX, ck["F"], device="cuda")
    past[int(DEC / TICK) + 1:, :NG] = 0.0
    # 2026-12-11: nets trained with the song event map take extra inputs; rated clips have no map (zeros, as in training)
    padx = lambda x: torch.nn.functional.pad(x.float(), (0, mu.shape[0] - x.shape[-1])) if x.shape[-1] < mu.shape[0] else x.float()
    norm = lambda x, m: ((padx(x) - mu) / sd) * m[..., None] * past

    def fit_e(e):
        e = torch.as_tensor(e, dtype=torch.float32, device="cuda")
        if e.shape[-1] < ne:
            e = torch.cat([e, torch.full((len(e), ne - e.shape[-1]), -2.0, device="cuda")], -1)
        return e[:, :ne]
    Dx, Dm, De = D["x"].cuda(), D["mask"].cuda(), fit_e(np.array(_rated_match(D), np.float32))
    Qx, Qe = Q["x"].cuda(), fit_e(Q["e"])
    Qm = torch.zeros(len(Qx), TMAX, dtype=torch.bool, device="cuda")
    Qm[:, :TT.T_LIVE] = True
    with torch.no_grad():
        sd_ = torch.cat([net(norm(Dx[k:k + 128], Dm[k:k + 128]), Dm[k:k + 128], De[k:k + 128]).float() for k in range(0, len(Dx), 128)])
        sq_ = torch.cat([net(norm(Qx[k:k + 256], Qm[k:k + 256]), Qm[k:k + 256], Qe[k:k + 256]).float() for k in range(0, len(Qx), 256)])
    return sd_.cpu().numpy(), sq_.cpu().numpy()


def compare(a_path: str, b_path: str, boot: int = 5000) -> dict:
    D, Q, mp, tp = gate_pairs()
    out = {"A": os.path.basename(a_path), "B": os.path.basename(b_path)}
    ok = {}
    for nm, p in (("A", a_path), ("B", b_path)):
        sd_, sq_ = scores(p, D, Q)
        ok[nm] = (np.array([sd_[a] > sd_[b] for _, a, b in mp], float), np.array([sq_[a] > sq_[b] for _, a, b in tp], float))
    for nm in ("A", "B"):
        m_, t_ = ok[nm]
        out[nm + ": moments / transitions / mean (as the gate) / pooled"] = [
            round(m_.mean(), 3), round(t_.mean(), 3), round((m_.mean() + t_.mean()) / 2, 3), round(np.concatenate([m_, t_]).mean(), 3)]
    groups = np.array([g for g, _, _ in mp] + [g for g, _, _ in tp])
    d = np.concatenate(ok["B"]) - np.concatenate(ok["A"])
    out["pairs where they disagree"] = int((d != 0).sum())
    out["of those, B right"] = int((d > 0).sum())
    gid = {g: np.flatnonzero(groups == g) for g in np.unique(groups)}
    keys = list(gid)
    is_m = np.array([g < 10_000 for g in groups])
    rng = np.random.default_rng(0)
    wins_mean = wins_pool = 0
    for _ in range(boot):
        ix = np.concatenate([gid[keys[k]] for k in rng.integers(0, len(keys), len(keys))])
        dm, dt = d[ix][is_m[ix]], d[ix][~is_m[ix]]
        wins_mean += ((dm.mean() if len(dm) else 0) + (dt.mean() if len(dt) else 0)) / 2 > 0
        wins_pool += d[ix].mean() > 0
    out["chance B is really better (gate mean, bootstrap)"] = round(wins_mean / boot, 3)
    out["chance B is really better (pooled pairs, bootstrap)"] = round(wins_pool / boot, 3)
    out["verdict"] = ("B better" if wins_mean / boot >= 0.9 else "A better" if wins_mean / boot <= 0.1 else "no clear difference")
    with open(OUT, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(out) + "\n")
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from .gpu import job
    with job("gate_compare", need_mb=1500):
        print(json.dumps(compare(sys.argv[1], sys.argv[2]), indent=1), flush=True)
