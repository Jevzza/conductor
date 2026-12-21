"""Paired gate (2026-12-10). Is net B really better than net A on the held-out ratings, or just luckier?

The gate is small (about 40 rated moments, 119 Good/Bad pairs, plus 646 transition test pairs), so one net's score
moves +-0.03 by chance. Both nets are scored on exactly the same pairs; only the pairs where they DISAGREE carry
information. A bootstrap over rated moments / transition sets (pairs from one moment move together) gives the chance
that B beats A on the pooled pairs.

  python -m conductor.nn.gate_compare A.pt B.pt        -> cache/nn/gate_compare.json (appends)
  python -m conductor.nn.gate_compare guard OLD.pt NEW.pt   2026-12-19: the gate as a guard - exit 2 when it blocks the new
                                                            net (the old one is clearly better), else 0. Not progress.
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
        from .conductor_net import pad_e
        return pad_e(e, ne)
    Dx, Dm, De = D["x"].cuda(), D["mask"].cuda(), fit_e(np.array(_rated_match(D), np.float32))
    Qx, Qe = Q["x"].cuda(), fit_e(Q["e"])
    Qm = torch.zeros(len(Qx), TMAX, dtype=torch.bool, device="cuda")
    Qm[:, :TT.T_LIVE] = True
    with torch.no_grad():
        sd_ = torch.cat([net(norm(Dx[k:k + 128], Dm[k:k + 128]), Dm[k:k + 128], De[k:k + 128]).float() for k in range(0, len(Dx), 128)])
        sq_ = torch.cat([net(norm(Qx[k:k + 256], Qm[k:k + 256]), Qm[k:k + 256], Qe[k:k + 256]).float() for k in range(0, len(Qx), 256)])
    return sd_.cpu().numpy(), sq_.cpu().numpy()


def compare(a_path: str, b_path: str, boot: int = 5000, log: bool = True) -> dict:
    """log=False: nothing is appended to cache/nn/gate_compare.jsonl (tests, the guard inside another job's own log)."""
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
    if log:
        with open(OUT, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")
    return out


# 2026-12-19 training fix, A3 (user decision 4): the gate stays in promotion as a GUARD only. It is about 40 rated moments
# of the old move types and moves +-5 to 9 points by chance, so it cannot show that a new net is better; it can still
# show that the old net is clearly better, and then it blocks. Progress is read from nn/scoreboard.py.
GUARD_AT = 0.1            # blocks when the chance that the new net is really better is this low: compare()'s "A better"


def guard_of(out: dict) -> dict:
    """The guard's answer from one compare() result (A = the old net, B = the new one). Pure: no GPU, no file."""
    p = float(out["chance B is really better (gate mean, bootstrap)"])
    blocks = out["verdict"] == "A better" if "verdict" in out else p <= GUARD_AT   # (the verdict is cut on the unrounded chance)
    if out.get("pairs where they disagree") == 0:        # the two nets order every pair the same way: compare() counts "B > A"
        blocks = False                                   # never, so its chance is 0 and its verdict "A better" - nothing is worse
    return {"old": out.get("A"), "new": out.get("B"), "blocks": bool(blocks),
            "chance the new net is really better": p,
            "says": "blocks: the old net is clearly better on the held-out ratings" if blocks
                    else "does not block (a guard, not a measure of progress)"}


def guard(old_path: str, new_path: str, boot: int = 5000, log: bool = True) -> dict:
    """Does the paired gate block the new net? {"old", "new", "blocks", "chance the new net is really better", "says"}."""
    return guard_of(compare(old_path, new_path, boot, log))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from .gpu import job
    a = sys.argv[1:]
    if a and a[0] == "guard":                             # python -m conductor.nn.gate_compare guard OLD.pt NEW.pt -> exit 2 = blocks
        with job("gate_compare guard", need_mb=1500):
            g = guard(a[1], a[2])
            print(json.dumps(g, indent=1), flush=True)
        sys.exit(2 if g["blocks"] else 0)
    with job("gate_compare", need_mb=1500):
        print(json.dumps(compare(sys.argv[1], sys.argv[2]), indent=1), flush=True)
