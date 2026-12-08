"""Does SeamNet add anything to the deployed taste model? (2026-12-08)

The taste model's own 5-fold test gives an out-of-fold probability for each of your head-to-heads. SeamNet hears
both clips of a head-to-head; its score difference is added to the taste model's log-odds with a weight chosen on
SeamNet's VAL clips and judged only on head-to-heads whose clips are both in SeamNet's never-seen TEST split.

  python -m conductor.nn.compare   -> cache/nn/compare.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from .seam import HERE, OUT
from .seam_ft import LAB, MODEL_FT, _clip_scores, _clip_path


def _k(at, r):
    st = tuple((s.get("style"), round(float(s.get("t_in") or 0), 1)) for s in (r.get("steps") or []))
    return (str(at), r.get("a"), round(float(r.get("t_out") or 0), 1), r.get("b"), round(float(r.get("t_in") or 0), 1), st)


def main() -> dict:
    import torch
    from sklearn.ensemble import HistGradientBoostingClassifier
    from .. import ab
    from .seam import build

    # clip of every rated route
    raw = json.load(open(os.path.join(HERE, "review", "ab", "answers.json"), encoding="utf-8"))
    clip = {}
    for a in raw:
        if a.get("kind") == "quad":
            q = a["quad"]
            for o, c in zip(q.get("options") or [], q.get("clips") or []):
                clip[_k(a.get("at"), o)] = c
        elif "pair" in a:
            p = a["pair"]
            clip[_k(a.get("at"), p["a"])] = p.get("clip_a")
            clip[_k(a.get("at"), p["b"])] = p.get("clip_b")

    # SeamNet score + split for every clip it has windows for
    D = torch.load(LAB, weights_only=False)
    net = build().cuda()
    net.load_state_dict(torch.load(MODEL_FT, map_location="cuda", weights_only=False)["state"])
    net.eval()
    seam, part = {}, {}
    cl = D["clips"]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(cl), 64):
            b = cl[s:s + 64]
            v = _clip_scores(net, torch.stack([c["x"] for c in b]).cuda(), torch.stack([c["mask"] for c in b]).cuda())
            for c, x in zip(b, v.float().cpu().tolist()):
                seam[os.path.normcase(c["path"])], part[os.path.normcase(c["path"])] = x, c["part"]

    def look(r):
        c = clip.get(_k(r.get("_at"), r))
        p = _clip_path(c) if c else None
        p = os.path.normcase(p) if p else None
        return (seam.get(p), part.get(p)) if p else (None, None)

    # the deployed taste model's own out-of-fold test (same code path as ab.train_taste)
    lib = ab.training_library()
    by = {t.title: t for t in lib.tracks}
    rows = [r for r in ab.labelled(lib) if r["a"] in by and r["b"] in by]
    from .. import routes as _routes
    for r in rows:
        if len(_routes.as_route(r)["steps"]) > 1:
            r["w"] = r.get("w", 1.0) * (0.5 if r.get("w") != 2.0 else 1.0)
    pairs = ab.taste_pairs(rows)
    if ab.TRAIN_SINCE:
        pairs = [p for p in pairs if p[0].get("w") == 2.0 and str(p[0].get("_at") or "") >= ab.TRAIN_SINCE]
    cache = {}
    def fv(r):
        if id(r) not in cache:
            cache[id(r)] = ab._feat(by, r)
        return cache[id(r)]
    keys = sorted({k for a, b, _, _ in pairs for k in (*fv(a), *fv(b))})
    vec = lambda r: np.array([fv(r).get(k, 0.0) for k in keys])
    Dx = np.array([vec(a) - vec(b) for a, b, _, _ in pairs])
    Wt = np.array([w for _, _, w, _ in pairs])
    G = np.array([g % 5 for _, _, _, g in pairs])
    X = np.vstack([Dx, -Dx]); y = np.r_[np.ones(len(Dx)), np.zeros(len(Dx))]; w = np.r_[Wt, Wt]; g = np.r_[G, G]
    oof = np.zeros(len(Dx))
    for f in range(5):
        tr, te = g != f, G == f
        if te.any():
            m = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05, l2_regularization=1.0)
            m.fit(X[tr], y[tr], sample_weight=w[tr])
            oof[te] = m.predict_proba(Dx[te])[:, 1]

    recs = []
    for (a, b, _, _), p in zip(pairs, oof):
        (sa, pa), (sb, pb) = look(a), look(b)
        if sa is None or sb is None:
            continue
        sp = pa if pa == pb else "mixed"
        recs.append((float(np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))), sa - sb, sp, a.get("_kind")))
    acc = lambda rs, lam: (sum((t + lam * s) > 0 for t, s, _, _ in rs) / len(rs)) if rs else None
    val = [r for r in recs if r[2] == "val"]
    test = [r for r in recs if r[2] == "test"]
    grid = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    lam = max(grid, key=lambda l: (acc(val, l) or 0, -l))
    rep = {"head_to_heads_total": len(pairs), "with_both_clips_heard": len(recs),
           "taste_model_all_pairs": round(float((oof > 0.5).mean()), 3),
           "weight_chosen_on_val": lam, "val_pairs": len(val), "test_pairs": len(test),
           "test: taste model alone": round(acc(test, 0.0), 3) if test else None,
           "test: SeamNet alone": round(sum(s > 0 for _, s, _, _ in test) / len(test), 3) if test else None,
           "test: taste + SeamNet": round(acc(test, lam), 3) if test else None,
           "test 'how to blend' picks: taste / combined": [round(acc([r for r in test if r[3] == "how"], l), 3)
                                                           for l in (0.0, lam)] if any(r[3] == "how" for r in test) else None,
           "all heard pairs (SeamNet saw 70% in training - optimistic): taste / SeamNet / combined":
               [round(acc(recs, 0.0), 3), round(sum(s > 0 for _, s, _, _ in recs) / len(recs), 3), round(acc(recs, lam), 3)]}
    json.dump(rep, open(os.path.join(OUT, "compare.json"), "w", encoding="utf-8"), indent=1)
    return rep


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps(main(), indent=1))
