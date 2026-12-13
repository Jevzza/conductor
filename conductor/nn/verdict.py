"""Verdict from the judge's tags (2026-12-08).

JudgeNet predicts your tags well on unseen moments (clunky 0.94, reacts 0.92 ...) but its single verdict head ranks
options within a moment no better than a lookup table. Your verdict is largely your reasons added up, so this
learns the verdict FROM the predicted tags: a pairwise model over options of the same moment (better option's tag
profile minus the worse one's), trained and tested by moment folds on JudgeNet's out-of-fold tag predictions
(the tags themselves were predicted on moments JudgeNet never saw - nothing here has seen its test moment).

  python -m conductor.nn.verdict    -> cache/nn/verdict_check.json
"""
from __future__ import annotations

import json
import os
import random
import sys

import numpy as np

from .seam import HERE
from .decisions import DATA, TAGS, _metrics


def main(folds: int = 5) -> dict:
    import torch
    from sklearn.linear_model import LogisticRegression
    D = torch.load(DATA, weights_only=False)
    oof = np.load(os.path.join(HERE, "cache", "nn", "judge_oof.npz"))
    P = oof["tags"]
    y = D["y"].numpy()
    kinds = sorted(set(D["kind"]))
    K = np.array([[float(k == kk) for kk in kinds] for k in D["kind"]])
    feats = {"tags": P, "tags + option kind": np.hstack([P, K])}
    mids = sorted(set(D["moment"]))
    random.Random(7).shuffle(mids)
    fold = {m: i % folds for i, m in enumerate(mids)}
    by_m = {}
    for i, m in enumerate(D["moment"]):
        by_m.setdefault(m, []).append(i)
    out = {"JudgeNet verdict head (before)": _metrics(D, list(range(len(y))), oof["verdict"]),
           "option kind's average (baseline)": _metrics(D, list(range(len(y))), oof["kind"] + 1e-6 * np.random.RandomState(0).rand(len(y)))}
    coefs = {}
    for name, X in feats.items():
        s = np.zeros(len(y))
        for f in range(folds):
            tr = [m for m in mids if fold[m] != f]
            Xp, yp = [], []
            for m in tr:
                ids = by_m[m]
                for a in ids:
                    for b in ids:
                        if y[a] > y[b] + 0.3:
                            Xp += [X[a] - X[b], X[b] - X[a]]
                            yp += [1, 0]
            clf = LogisticRegression(C=0.3, max_iter=2000, fit_intercept=False).fit(np.array(Xp), np.array(yp))
            te = [i for i, m in enumerate(D["moment"]) if fold[m] == f]
            s[te] = X[te] @ clf.coef_[0]
        out[f"verdict from {name} (pairwise, 5-fold)"] = _metrics(D, list(range(len(y))), s + 1e-9 * np.random.RandomState(1).rand(len(y)))
        if name == "tags":
            full = []
            for m in mids:
                ids = by_m[m]
                full += [(X[a] - X[b], 1) for a in ids for b in ids if y[a] > y[b] + 0.3]
            Xf = np.array([x for x, _ in full])
            clf = LogisticRegression(C=0.3, max_iter=2000, fit_intercept=False).fit(np.vstack([Xf, -Xf]), np.r_[np.ones(len(Xf)), np.zeros(len(Xf))])
            coefs = dict(sorted({t: round(float(c), 2) for t, c in zip(TAGS, clf.coef_[0])}.items(), key=lambda kv: -kv[1]))
    out["what your verdict weighs (tag weights, all data)"] = coefs
    json.dump(out, open(os.path.join(HERE, "cache", "nn", "verdict_check.json"), "w", encoding="utf-8"), indent=1)
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps(main(), indent=1))
