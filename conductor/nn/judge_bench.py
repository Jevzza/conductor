"""Judge bench (plan stage R0, docs/self_training_plan.md): one fixed test for every reward-model change.

  moments      5-fold CV by moment on the rated moment options (fixed folds and seeds): pairs ordered like the
               trainer, and the rating of the judge's #1 pick
  transitions  the test half of the rated quads/pairs (646 pairs), never trained on; the judge ensemble from all
               folds scores it. Reference: the song-match teacher alone (0.562), chance 0.5.

Every run appends one line to cache/nn/judge_bench.jsonl.

  python -m conductor.nn.judge_bench base            R0: today's judge
  python -m conductor.nn.judge_bench trans [w]       R1: + the transition ratings (training half) as extra pairs
  python -m conductor.nn.judge_bench student [w]     R2: R1 + MERT student features (needs mert_student feats)
"""
from __future__ import annotations

import json
import os
import random
import sys
import time

import numpy as np

from .seam import HERE
from .decisions import DATA, TMAX, _fit, _metrics

LOG = os.path.join(HERE, "cache", "nn", "judge_bench.jsonl")


def bench(name: str, folds: int = 5, seeds: int = 3, w_trans: float = 0.0, note: str = "", student: bool = False) -> dict:
    import torch
    from . import transition_test as TT
    t0 = time.time()
    D = torch.load(DATA, weights_only=False)
    Q = torch.load(TT.ITEMS, weights_only=False)
    Qx = Q["x"]
    if student:                                   # R2: + what the MERT student hears (48 dims per tick)
        from .mert_student import FEATS
        SF = torch.load(FEATS, weights_only=False)
        D = dict(D, x=torch.cat([D["x"], SF["moments"].float() * D["mask"][..., None]], -1))
        Qx = torch.cat([Qx, SF["transitions"].float()], -1)
    Qm = torch.zeros(len(Qx), TMAX, dtype=torch.bool)
    Qm[:, :TT.T_LIVE] = True
    q_tr, q_te = TT.set_pairs(Q["sets"], "train"), TT.set_pairs(Q["sets"], "test")
    mids = sorted(set(D["moment"]))
    random.Random(42).shuffle(mids)
    fold = {mm: k % folds for k, mm in enumerate(mids)}
    s = np.zeros(len(D["y"]))
    qs = np.zeros(len(Qx))
    S_all = np.zeros((seeds, len(D["y"])))            # per-seed scores: the ensemble spread is the confidence (R3)
    Q_all = np.zeros((seeds * folds, len(Qx)))
    extra = (Qx, Qm, q_tr, w_trans) if w_trans > 0 else None
    for f in range(folds):
        tr = [i for i, mm in enumerate(D["moment"]) if fold[mm] != f]
        te = [i for i, mm in enumerate(D["moment"]) if fold[mm] == f]
        for sd_ in range(seeds):
            model, mu, sd = _fit(D, tr, seed=sd_, extra=extra)
            with torch.no_grad():
                x, m = D["x"][te].cuda(), D["mask"][te].cuda()
                v_ = model((x - mu) / sd * m[..., None], m)[0].float().cpu().numpy()
                s[te] += v_ / seeds
                S_all[sd_, te] = v_
                xq, mq = Qx.cuda(), Qm.cuda()
                vq = model((xq - mu) / sd * mq[..., None], mq)[0].float().cpu().numpy()
                qs += vq / (seeds * folds)
                Q_all[f * seeds + sd_] = vq
            del model
        print(f"fold {f + 1}/{folds}", flush=True)
    mom = _metrics(D, list(range(len(D["y"]))), s)
    qa = lambda pr: round(float(np.mean([1.0 if qs[a] > qs[b] else 0.5 if qs[a] == qs[b] else 0.0 for a, b in pr])), 3)
    rep = {"name": name, "when": time.strftime("%Y-%m-%d %H:%M"), "note": note, "folds": folds, "seeds": seeds,
           "w_trans": w_trans, "student": student,
           "moments: pairs ordered like you": mom["within-moment pairs ranked like you"],
           "moments: #1 pick rated Good/Close": mom["its #1 pick is one you rated Good/Close"],
           "moments: Good vs Bad AUC": mom["Good vs Bad AUC"], "moment pairs n": mom["pairs n"],
           "transitions test half: pairs ordered like you": qa(q_te), "transition test pairs n": len(q_te),
           "transitions train half (seen if w_trans > 0)": qa(q_tr), "secs": round(time.time() - t0, 1)}
    # R3: are confident calls (every ensemble member orders the pair the same way) more often right?
    def conf_split(pr, A):
        ok_c, ok_u = [], []
        for a_, b_ in pr:
            d = A[:, a_] - A[:, b_]
            agree = abs((d > 0).mean() - 0.5) * 2                     # 1 = all members agree
            (ok_c if agree >= 0.999 else ok_u).append(float(d.mean() > 0))
        r = lambda v: (round(float(np.mean(v)), 3), len(v)) if v else (None, 0)
        return {"all members agree: right (n)": r(ok_c), "members split: right (n)": r(ok_u)}
    by_m = {}
    yv = D["y"].numpy()
    for i, mm in enumerate(D["moment"]):
        by_m.setdefault(mm, []).append(i)
    m_pairs = [(a_, b_) for ids in by_m.values() for a_ in ids for b_ in ids if yv[a_] > yv[b_] + 0.3]
    rep["R3 moments: confidence"] = conf_split(m_pairs, S_all)
    rep["R3 transitions test: confidence"] = conf_split(q_te, Q_all)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rep) + "\n")
    return rep


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    a = sys.argv[1:]
    from .gpu import job
    with job("judge bench", need_mb=1500):
        if a and a[0] == "ensemble":
            r = bench("R3 ensemble (R2 + 5 seeds)", w_trans=0.5, student=True, seeds=5)
        elif a and a[0] == "student":
            r = bench("R2 + MERT student ears", w_trans=float(a[1]) if len(a) > 1 else 0.5, student=True)
        elif a and a[0] == "trans":
            r = bench("R1 + transition ratings", w_trans=float(a[1]) if len(a) > 1 else 1.0)
        else:
            r = bench("R0 base judge")
    print(json.dumps(r, indent=1))
