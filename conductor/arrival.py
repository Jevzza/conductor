"""Arrival model (2026-12-03): from all the enemy telemetry, how likely are 5+ enemies within 20 m in 2-8 s?

Trained on every recording that has the new enemy telemetry (foe_* / eta_*). First test on 2 sessions:
ranking AUC 0.93-0.97 against the eta_5 rule's 0.86-0.87.

Used to pick moment sets now. The plan is to switch the live mod's "enemies closing in" trigger from the eta_5 rule
to this model on 2026-12-06, once more missions are recorded and it beats the rule on every held-out session.

    python -m conductor.arrival train      # (re)train on all recordings, prints a held-out check per session
"""
from __future__ import annotations

import bisect
import collections
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(HERE, "models", "arrival.joblib")
STEP = 0.5
HORIZON = (2.0, 8.0)
FEATS = ["foe_10", "foe_20", "foe_40", "foe_70", "foe_nearest", "foe_coming", "foe_closing", "foe_speed", "foe_known",
         "foe_new5", "foe_groups", "foe_reads", "eta_1", "eta_5", "eta_10", "eta_20", "eta_bulk", "speed", "nearest_ally",
         "tension", "kills_5s", "player_attack_intensity", "minion_counter_global", "aggro_near", "mon_dist", "mon_eta",
         "toughness"]
DELTA = ["foe_20", "foe_40", "foe_70", "foe_nearest", "eta_5", "foe_coming"]
DEF = {"foe_nearest": 200.0, "eta_1": 99.0, "eta_5": 99.0, "eta_10": 99.0, "eta_20": 99.0, "eta_bulk": 99.0,
       "mon_dist": 999.0, "mon_eta": 99.0}


def _val(params, n):
    v = params.get(n)
    return float(v) if isinstance(v, (int, float)) else DEF.get(n, 0.0)


class Predictor:
    """Feed it the live/replayed params every tick; it keeps 2 s of history for the trend features."""

    def __init__(self, model=None):
        self.model = model if model is not None else load()
        self.hist = collections.deque()

    def update(self, t: float, params) -> float | None:
        v = self.feat(t, params)
        return None if v is None else float(self.model.predict_proba(np.array([v]))[0, 1])

    def feat(self, t: float, params) -> list | None:
        """The model's input row at t (keeps the 2 s history); None = no model. Replays batch these
        (2026-12-05: one predict per 0.4 s step was ~30 % of a moments run, on every core)."""
        x = [_val(params, n) for n in FEATS]
        self.hist.append((t, x))
        while self.hist and self.hist[0][0] < t - 2.0 - 1e-6:
            self.hist.popleft()
        if self.model is None:
            return None
        old = self.hist[0][1] if t - self.hist[0][0] >= 1.5 else x
        d = [x[FEATS.index(n)] - old[FEATS.index(n)] for n in DELTA]
        return x + d


def load():
    try:
        import joblib
        return joblib.load(MODEL)
    except Exception:
        return None


def _recordings():
    out = []
    for f in sorted(glob.glob(os.path.join(HERE, "recordings", "darktide_*.jsonl"))):
        with open(f, encoding="utf-8", errors="replace") as fh:
            head = fh.read(3_000_000)
        if '"name":"foe_20"' in head:
            out.append(f)
    return out


def _table(path):
    S = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        if '"param"' not in line:
            continue
        try:
            e = json.loads(line)
        except Exception:
            continue
        t, v = e.get("t"), e.get("value")
        if isinstance(t, (int, float)) and isinstance(v, (int, float)):
            S.setdefault(e.get("name"), ([], []))
            S[e["name"]][0].append(t)
            S[e["name"]][1].append(float(v))
    if "foe_20" not in S:
        return None
    g = np.arange(S["foe_20"][0][0], S["foe_20"][0][-1], STEP)

    def col(n):
        if n not in S:
            return np.full(len(g), DEF.get(n, 0.0))
        ts, vs = S[n]
        j = np.searchsorted(ts, g, side="right") - 1
        return np.where(j >= 0, np.asarray(vs)[np.clip(j, 0, None)], DEF.get(n, 0.0))

    X = np.stack([col(n) for n in FEATS], 1)
    k = int(2.0 / STEP)
    idx = [FEATS.index(n) for n in DELTA]
    D = np.vstack([np.zeros((k, len(idx))), X[k:, idx] - X[:-k, idx]])
    X = np.hstack([X, D])
    f20 = X[:, FEATS.index("foe_20")]
    a, b = int(HORIZON[0] / STEP), int(HORIZON[1] / STEP)
    y = np.array([(f20[i + a:i + b + 1] >= 5).any() for i in range(len(g))])
    calm = f20 < 3
    return X[calm], y[calm]


def _fit(X, y):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15).fit(X, y)


def train():
    from sklearn.metrics import roc_auc_score
    data = [(os.path.basename(f), _table(f)) for f in _recordings()]
    data = [(n, d) for n, d in data if d is not None and len(d[1]) > 200 and 0 < d[1].mean() < 1]
    print(f"{len(data)} recordings with enemy telemetry", flush=True)
    for k, (name, (Xte, yte)) in enumerate(data):            # leave one recording out at a time
        rest = [d for j, (_, d) in enumerate(data) if j != k]
        if not rest:
            continue
        m = _fit(np.vstack([r[0] for r in rest]), np.concatenate([r[1] for r in rest]))
        p = m.predict_proba(Xte)[:, 1]
        eta = Xte[:, FEATS.index("eta_5")]
        print(f"  held out {name}: model AUC {roc_auc_score(yte, p):.2f}  vs eta_5 rule {roc_auc_score(yte, -eta):.2f}", flush=True)
    m = _fit(np.vstack([d[0] for _, d in data]), np.concatenate([d[1] for _, d in data]))
    import joblib
    os.makedirs(os.path.dirname(MODEL), exist_ok=True)
    joblib.dump(m, MODEL)
    print("saved", MODEL, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        train()
