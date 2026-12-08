"""Automatic reward: react a lot, without sounding clunky (2026-12-08, user's design).

User: "aims for being quite reactive, and then based on how reactive it is compared against the clunky transition
score, would rate it higher. If it does a transition and it's a big delta compared to the original song and the
clunky transition doesn't pick it up, then that's labeled as an automatic success."

  delta     how far the option's sound moved from the same moment's "keep the song" option (loudness + low/mid/high
            energy per 0.4 s tick, mean absolute difference) - measured, not predicted
  reacts    JudgeNet's P("clearly reacts")                                   } out-of-fold: predicted on moments
  clunky    JudgeNet's P("clunky transition")                                } the judge never trained on
Rules are checked against YOUR verdicts within each moment; auto-success = big delta + low clunky.

  python -m conductor.nn.reward     -> cache/nn/reward_check.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from .seam import HERE
from .decisions import DATA, TAGS, _metrics


def delta(D) -> np.ndarray:
    """Per option: mean |sound - keep option's sound| over the ticks both have audio (0 for the keep option)."""
    x, m = D["x"].numpy(), D["mask"].numpy()
    H = x[..., -6:-2]                                  # loudness, low, mid, high (scaled)
    has = x[..., -1] > 0
    by_m = {}
    for i, mm in enumerate(D["moment"]):
        by_m.setdefault(mm, []).append(i)
    out = np.full(len(x), np.nan)
    for ids in by_m.values():
        keep = [i for i in ids if D["kind"][i] == "keep"]
        if not keep:
            continue
        k = keep[0]
        for i in ids:
            ok = has[i] & has[k] & m[i]
            out[i] = float(np.abs(H[i][ok] - H[k][ok]).mean()) if ok.any() else np.nan
    med = np.nanmedian(out)
    return np.where(np.isnan(out), med, out)


def main() -> dict:
    import torch
    D = torch.load(DATA, weights_only=False)
    oof = np.load(os.path.join(HERE, "cache", "nn", "judge_oof.npz"))
    tg = oof["tags"]
    pc, pr = tg[:, TAGS.index("clunky transition")], tg[:, TAGS.index("clearly reacts")]
    dl = delta(D)
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    idx = list(range(len(dl)))
    jit = 1e-6 * np.random.RandomState(0).rand(len(dl))
    rules = {"JudgeNet verdict (before)": oof["verdict"], "option kind's average (baseline)": oof["kind"],
             "not clunky": -pc, "delta (moves from the song)": dl, "clearly reacts (predicted)": pr,
             "delta x (1 - clunky)": dl * (1 - pc), "reacts x (1 - clunky)": pr * (1 - pc)}
    for lam in (0.5, 1.0, 2.0):
        rules[f"z(delta) - {lam} z(clunky)"] = z(dl) - lam * z(pc)
        rules[f"z(reacts) - {lam} z(clunky)"] = z(pr) - lam * z(pc)
    res = {name: _metrics(D, idx, s + jit) for name, s in rules.items()}
    # automatic success label: big delta, not clunky
    y = D["y"].numpy()
    base = float((y >= 0.6).mean())
    auto = {}
    for dq in (0.5, 0.6, 0.7):
        for cq in (0.1, 0.2, 0.3):
            sel = (dl >= np.quantile(dl, dq)) & (pc <= cq)
            if sel.sum() >= 10:
                auto[f"delta top {int(100 * (1 - dq))}% & clunky<={cq}"] = {
                    "options": int(sel.sum()), "you rated Good/Close": round(float((y[sel] >= 0.6).mean()), 3),
                    "you rated Good": round(float((y[sel] == 1.0).mean()), 3)}
    rep = {"base rate Good/Close": round(base, 3), "base rate Good": round(float((y == 1.0).mean()), 3),
           "rules": res, "auto-success labels": auto}
    json.dump(rep, open(os.path.join(HERE, "cache", "nn", "reward_check.json"), "w", encoding="utf-8"), indent=1)
    return rep


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps(main(), indent=1))
