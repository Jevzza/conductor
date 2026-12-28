"""Self-training loop, round one (2026-12-08).

No human in the loop: recorded missions are replayed, the director's options at every moment are rendered on the
GPU, the judge scores them, and a director network learns to pick what the judge likes. Your trainer ratings are
only the anchor: the judge learns from them, and a set of rated moments the judge never saw is the promotion gate.

  1. judge    JudgeNet (verdict + 22 tags) trained on the trainer ratings, minus the gate moments
  2. play     every 5 s of each recorded mission: the song that was playing + a set of candidate moves
              (keep it; drop to drums + bass for 4-16 s starting -2..+6 s around the moment), all rendered on the GPU
              (gpu_render, calibrated against your clips) and scored by the judge
  3. director a small network: game timeline -> which move, trained on the judge's scores (soft targets)
  4. gate     held-out rated moments where you judged "keep" vs "drop to drums + bass" differently:
              does the director pick the one you preferred more often than the baseline?

Action space is what the GPU renderer reproduces faithfully today (keep / stem drop). Song changes, hits, echo and
filters join as the renderer learns them.

  python -m conductor.nn.selftrain run [recordings]   -> cache/nn/selftrain_report.json, models/director.pt
"""
from __future__ import annotations

import glob
import json
import os
import pickle
import random
import sys
import time

import numpy as np

from .seam import HERE
from .decisions import DATA, TAGS, TMAX, TICK, _action, _game, _fit, net
from . import gpu_render as G

OUT = os.path.join(HERE, "cache", "nn", "selfplay")
DIRECTOR = os.path.join(HERE, "models", "director.pt")
DROPS = [(s, L) for s in (-2.0, 0.0, 2.0, 4.0, 6.0) for L in (4.0, 8.0, 12.0, 16.0)]
ACTIONS = ["keep"] + [f"drop {s:+.0f}s/{L:.0f}s" for s, L in DROPS]
KEEP_FIELDS = ("t", "game", "dir", "foe20", "eta5", "kills", "inten", "tens", "p", "pe", "rest", "combat", "obj", "pos")


# ── 1. missions ──────────────────────────────────────────────────────────────
def missions(limit: int | None = None):
    """[(recording, rows)] replayed with the current director, cached; rows carry the song key."""
    from .. import moments as M
    from ..profile import Profile
    from ..train_libs import _libs
    os.makedirs(OUT, exist_ok=True)
    prof = Profile.load(os.path.join(HERE, "profiles", "darktide.json"))
    lib = None
    seen, out = set(), []
    files = sorted(glob.glob(os.path.join(HERE, "recordings", "darktide_*.jsonl")), key=os.path.getmtime, reverse=True)
    for f in files:
        if limit is not None and len({n for n, _ in out}) >= limit:
            break
        sz = os.path.getsize(f)
        if sz in seen:
            continue
        seen.add(sz)
        # 2026-12-18 (CONDUCTOR_MISSION_END): stretches run on through the victory cutscene + results screen: own cache
        cp = os.path.join(OUT, os.path.basename(f) + (".rows_end.pkl" if os.environ.get("CONDUCTOR_MISSION_END", "0") == "1" else ".rows.pkl"))
        if os.path.exists(cp):
            k_, rs = pickle.load(open(cp, "rb"))
            if k_ == os.path.getmtime(f):
                out += [(os.path.basename(f), r) for r in _no_hub(f, rs)]
                continue
        ev = M._events(f)
        if not any(e.kind == "param" and e.data.get("name") == "foe_20" for _, e in ev[:20000]):
            continue
        if lib is None:
            lib = next(iter(_libs().values()))[0]
        rs = []
        for span in M._missions(ev):
            print(f"replaying {os.path.basename(f)} {span[0]:.0f}-{span[1]:.0f}", flush=True)
            rows = M.replay(f, span, lib, prof)[0]
            keys = {}
            for r in rows:
                tr = r.get("track")
                if tr is not None and tr.path not in keys:
                    ks = [k for k in (G.key_for(tr.path), G.key_for(tr.title)) if k]
                    from .conductor_net import _meta as _cn_meta
                    tab = _cn_meta()                             # the copy training has audio for, when there are two
                    keys[tr.path] = next((k for k in ks if k in tab), ks[0] if ks else None)
            rs.append([dict({k: r.get(k) for k in KEEP_FIELDS}, key=keys.get(r["track"].path) if r.get("track") else None)
                       for r in rows])
        pickle.dump((os.path.getmtime(f), rs), open(cp, "wb"))
        out += [(os.path.basename(f), r) for r in _no_hub(f, rs, ev)]
    return out


def _no_hub(f, rs, ev=None):
    """CONDUCTOR_SKIP_HUB=1 (training, 2026-12-18): leave out the stretches that are time on the ship (moments.hub_spans);
    the hub says music_game_state "mission" too. Rows are kept in the cache; they are only dropped here."""
    if os.environ.get("CONDUCTOR_SKIP_HUB", "0") != "1":
        return rs
    from .. import moments as M
    hub = M.hub_spans(f, ev)
    if not hub:
        return rs
    first = lambda r: next((x.get("t") for x in r if isinstance(x.get("t"), (int, float))), None)
    fight = lambda r: any((x.get("foe20") or 0) > 0 for x in r)      # enemies came close: a fight (Psykhanium etc.), kept
    return [r for r in rs if fight(r) or not any(a - 1.0 <= (first(r) or -1e9) <= b for a, b in hub)]


# ── 2. play ──────────────────────────────────────────────────────────────────
def _moments(miss, every_s=5.0):
    """(game (TMAX,18), T, key, song pos at clip start) for every window where one song plays throughout."""
    from ..moments import _strip, PRE_S, POST_S, STEP
    a, b = int(PRE_S / STEP), int(POST_S / STEP)
    out = []
    for name, rows in miss:
        for i in range(a + 1, len(rows) - b - 1, int(every_s / STEP)):
            w = rows[i - a:i + b + 1]
            k = w[0]["key"]
            if k is None or any(r["key"] != k for r in w) or w[0]["pos"] is None:
                continue
            if any(abs((r["pos"] - w[0]["pos"]) - (r["t"] - w[0]["t"])) > 0.5 for r in w[::10]):
                continue                                              # the song looped/jumped inside the window
            strip = _strip(rows, i, [])
            T = min(TMAX, len(strip["t"]))
            out.append({"game": _game(strip, TMAX), "T": T, "key": k, "at": float(w[0]["pos"]), "src": f"{name}@{rows[i]['t']:.0f}",
                        "rid": len(out)})
    return out


def augment(moms, copies: int = 4, seed: int = 0):
    """Made-up missions: variants of each real moment's game timeline. Crowd size, kills and intensity are scaled;
    time is warped around the decision (fights that build faster or slower) and shifted. The song and position are
    unchanged, so the teacher's verdict still reflects a real musical situation under a different game."""
    rng = np.random.default_rng(seed)
    out = []
    d = int(10.0 / TICK)                                       # decision tick
    for m in moms:
        out.append(m)
        T = m["T"]
        for _ in range(copies):
            g = m["game"].copy()
            r = float(np.exp(rng.uniform(np.log(0.7), np.log(1.4))))       # time warp
            sh = int(rng.integers(-3, 4))
            src = np.clip(d + (np.arange(TMAX) - d) / r - sh, 0, max(0, T - 1))
            lo = np.floor(src).astype(int)
            hi = np.minimum(lo + 1, max(0, T - 1))
            w = (src - lo)[:, None]
            cont = g[lo] * (1 - w) + g[hi] * w
            near = g[np.rint(src).astype(int)]
            g2 = cont.copy()
            g2[:, :10] = near[:, :10]                          # state one-hots stay one-hot
            g2[:, 17] = near[:, 17]                            # rest flag
            s_crowd, s_kill = rng.uniform(0.5, 1.7), rng.uniform(0.5, 1.8)
            g2[:, 10] = np.minimum(g2[:, 10] * s_crowd, 1.5)
            g2[:, 12] = np.minimum(g2[:, 12] * s_kill, 2.0)
            g2[:, 13] = g2[:, 13] * rng.uniform(0.6, 1.5)
            g2[T:] = 0
            out.append(dict(m, game=g2.astype(np.float32), _crowd=None, src=m["src"] + f" (made-up x{r:.2f} crowd x{s_crowd:.1f})", aug=True))
    return out


GAME_LEVEL = np.array([0.0, 2.0, 3.0, 4.0, 0.0], np.float32)        # calm, fight, horde, boss, rest -> intensity level


CROWD_PEAK_S, CROWD_MIN_PEAK = 15.0, 8.0                    # moments._crowd_curve: rolling peak, never below 8
FOLLOW_DOWN, FOLLOW_UP = 1.7, 0.25                           # moments FOLLOW_*: falls in ~0.5 s, builds over ~4 s


def crowd_curve(m) -> np.ndarray:
    """2026-12-10 user: intensity = the CROWD level from the clip reviews (moments._follow_gain, set 5A), not the
    game's state label (too coarse: "horde" for minutes). Per tick on the 0-4 music scale:
      enemies within 20 m vs their rolling 15 s peak (>= 8): <= 30 % = cleared, >= 50 % = full; 12+ near is always
      full; eased (drops fast, builds over ~4 s); full crowd = 3 (horde). Exception: a boss is always 4."""
    c = m.get("_crowd")
    if c is not None:
        return c
    g = m["game"]
    from . import fight as FT                                # CONDUCTOR_REAL_FIGHT: near and no fight yet is no crowd
    foe = FT.near(m)
    has = g[:, :10].sum(1) > 0
    n = int(CROWD_PEAK_S / TICK)
    pk = np.array([max(CROWD_MIN_PEAK, float(foe[max(0, k - n):k + 1].max())) for k in range(len(foe))])
    tgt = np.maximum(np.clip((foe / pk - 0.3) / 0.2, 0, 1), np.clip((foe - 6) / 6, 0, 1))
    out, v = np.zeros(len(tgt), np.float32), float(tgt[0])
    for k, t in enumerate(tgt):
        v = max(t, v - FOLLOW_DOWN * TICK) if t < v else min(t, v + FOLLOW_UP * TICK)
        out[k] = 3.0 * v
    if FT.ON:
        out = np.where(FT._strip(m)["eng"], out, np.minimum(out, np.float32(FT.WAIT_LEVEL)))
    boss = (g[:, 3] > 0.5) | (g[:, 8] > 0.5)                 # game or director says boss
    out[boss] = 4.0
    out[~has] = 0.0
    m["_crowd"] = out
    return out


def game_level(m, a: float = 10.0, b: float = 18.0) -> float:
    """What intensity the game calls for in the 8 s after the decision: the crowd level (boss = 4)."""
    c = crowd_curve(m)[int(a / TICK):int(b / TICK)]
    return float(c.mean()) if len(c) else 0.0


def music_levels(real, dash=None, batch: int = 32) -> np.ndarray:
    """(n_real, n_actions): the intensity teacher's level for the 8 s after the decision, heard by MERT on a real
    GPU audio mix of each candidate move (training-only teachers; nothing here ships)."""
    import torch
    from . import wave as Wv
    from .mert import load
    from .state_teacher import load_teacher, _embed
    from .gpu import release
    routes = _routes()
    model, clf = load(), load_teacher()
    C = clf[-1].out_features
    L = np.zeros((len(real), len(routes)), np.float32)
    jobs = [(i, a) for i in range(len(real)) for a in range(len(routes))]
    t0 = time.time()
    for k in range(0, len(jobs), batch):
        part = jobs[k:k + batch]
        cands = []
        for i, a in part:
            m, g = real[i], routes[a][1]
            gs = {st: [(t - 10.0, v) for t, v in pts] for st, pts in g.items()}
            cands.append([{"key": m["key"], "t0": 0.0, "t1": 1e4, "at": m["at"] + 10.0, "gains": gs}])
        y = Wv.render_batch(cands, 8.0)
        n = int(4.0 * Wv.SR)
        wins = torch.stack([y[:, :n], y[:, n:2 * n]], 1).reshape(-1, n)                 # two 4 s windows
        x = (wins - wins.mean(1, keepdim=True)) / (wins.std(1, keepdim=True) + 1e-7)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            hs = model(x.half(), output_hidden_states=True).hidden_states
            E = torch.cat([hs[3].float().mean(1), hs[12].float().mean(1)], -1)
            P = torch.softmax(clf(E.float()), 1)
        lv = (P * torch.arange(C, device="cuda")).sum(1).view(len(part), 2).mean(1).cpu().numpy()
        for (i, a), v in zip(part, lv):
            L[i, a] = v
        if dash is not None:
            el = time.time() - t0
            dash.step(k + len(part), **{"clips heard/s": round((k + len(part)) / max(el, 1e-6))})
    del model
    release()
    return L


def _routes():
    rs = [({"kind": "keep"}, {})]
    for s, L in DROPS:
        t0, t1 = 10.0 + s, 10.0 + s + L
        rs.append(({"kind": "stems_follow", "layers": [{"name": "drums + bass only", "t0": t0, "t1": t1}]},
                   {"top": [(-1.0, 1.0), (t0 - 0.01, 1.0), (t0 + 0.8, 0.0), (t1, 0.0), (t1 + 0.25, 1.0), (1e4, 1.0)]}))
    return rs


def _calib():
    c = json.load(open(os.path.join(HERE, "cache", "nn", "gpu_render_check.json"), encoding="utf-8"))
    return [c[n]["calibration"] for n in ("loudness", "low", "mid", "high", "flux")]


def play(moms, chunk=64):
    """Judge inputs (n_moments, n_actions, TMAX, F) built on the GPU, moment by moment in chunks."""
    import torch
    routes = _routes()
    acts = torch.tensor(np.stack([_action(r, [10.0], "", TMAX) for r, _ in routes])).cuda()       # (A, TMAX, Fa)
    cal = torch.tensor(_calib()).cuda()                                                            # (5, 2)
    for c0 in range(0, len(moms), chunk):
        part = moms[c0:c0 + chunk]
        cands = [[{"key": m["key"], "t0": 0.0, "t1": 1e4, "at": m["at"], "gains": g}] for m in part for _, g in routes]
        H = G.features_batch(G.render_batch(cands, 30.5), TMAX).view(len(part), len(routes), TMAX, 6)
        H[..., :5] = H[..., :5] * cal[:, 0] + cal[:, 1]
        T = torch.tensor([m["T"] for m in part]).cuda()
        live = (torch.arange(TMAX).cuda()[None] < T[:, None]).float()                           # (n, TMAX)
        H[..., 5] = live[:, None]
        H[..., :5] *= live[:, None, :, None]
        g = torch.tensor(np.stack([m["game"] for m in part])).cuda()
        X = torch.cat([g[:, None].expand(-1, len(routes), -1, -1), acts[None].expand(len(part), -1, -1, -1), H], -1)
        yield c0, X, live.bool()


# ── 3. judge and director ────────────────────────────────────────────────────
def _verdict_weights(train_moments):
    """Verdict from tags (verdict.py), fitted on the judge's out-of-fold tags of the training moments only."""
    import torch
    from sklearn.linear_model import LogisticRegression
    D = torch.load(DATA, weights_only=False)
    P = np.load(os.path.join(HERE, "cache", "nn", "judge_oof.npz"))["tags"]
    y = D["y"].numpy()
    by = {}
    for i, m in enumerate(D["moment"]):
        if m in train_moments:
            by.setdefault(m, []).append(i)
    Xp = [P[a] - P[b] for ids in by.values() for a in ids for b in ids if y[a] > y[b] + 0.3]
    Xp = np.array(Xp)
    clf = LogisticRegression(C=0.3, max_iter=2000, fit_intercept=False).fit(np.vstack([Xp, -Xp]), np.r_[np.ones(len(Xp)), np.zeros(len(Xp))])
    return clf.coef_[0]


def director_net(F=18, A=len(ACTIONS), d=64):
    import torch
    import torch.nn as nn

    class Director(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(F, d), nn.GELU())
            self.conv = nn.Sequential(nn.Conv1d(d, d, 5, padding=2), nn.GELU(), nn.Conv1d(d, d, 5, padding=2))
            self.pos = nn.Parameter(torch.zeros(1, TMAX, d))
            layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.out = nn.Linear(d, A)

        def forward(self, x, m):
            h = self.inp(x)
            h = h + self.conv(h.transpose(1, 2)).transpose(1, 2) + self.pos
            h = self.tf(h, src_key_padding_mask=~m)
            z = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp_min(1)
            return self.out(z)
    return Director()


def run(n_rec: int | None = 3, judge_seeds: int = 2, director_steps: int = 3000, gate_frac: float = 0.5, copies: int = 0,
        level_weight: float = 1.0) -> dict:
    import torch
    t_start = time.time()
    rep = {"recordings": n_rec}
    D = torch.load(DATA, weights_only=False)
    y = D["y"].numpy()

    # gate: rated moments where you judged keep vs drop-to-drums+bass differently (half held out entirely)
    pref = {}
    for i, (m, k) in enumerate(zip(D["moment"], D["kind"])):
        if k in ("keep", "stems_follow"):
            pref.setdefault(m, {}).setdefault(k, []).append(y[i])
    gate_all = sorted(m for m, v in pref.items() if len(v) == 2 and abs(np.mean(v["keep"]) - np.mean(v["stems_follow"])) > 0.1)
    random.Random(11).shuffle(gate_all)
    gate = set(gate_all[: int(len(gate_all) * gate_frac)])
    train_idx = [i for i, m in enumerate(D["moment"]) if m not in gate]
    rep["gate moments (never trained on)"] = len(gate)

    from .dash import Dash
    dash = Dash("self-training", ["teacher (judge)", "replay missions", "self-play on GPU", "intensity teacher", "Conductor net", "gate"])
    dash.kpi("gate moments held out", len(gate))
    npar = lambda mod: int(sum(p.numel() for p in mod.parameters()))
    dash.models([
        {"name": "Conductor net", "params": npar(director_net()), "role": "ships", "note": "telemetry → move; the one model that goes live"},
        {"name": "Judge", "params": npar(net(D["x"].shape[-1])) * judge_seeds, "role": "teacher",
         "note": f"{judge_seeds} copies, trained on your ratings; scores every candidate"},
        {"name": "SeamNet", "params": 4703417, "role": "teacher (joins next)", "note": "does a blend sound like real music"},
        {"name": "MERT-95M", "params": 94_400_000, "role": "teacher (joins next)", "note": "pretrained music model; never shipped"}])

    # 1. judge
    t0 = time.time()
    dash.phase("teacher (judge)", total=judge_seeds * 600, unit="steps", detail=f"{judge_seeds} models on {len(train_idx)} rated options")
    judges = []
    for s_ in range(judge_seeds):
        judges.append(_fit(D, train_idx, seed=s_, cb=lambda st, l, s_=s_: (dash.loss(f"judge {s_ + 1}", st, l),
                                                                              dash.step(s_ * 600 + st))))
    dash.net(judges[0][0], ((D["x"][:1].cuda() - judges[0][1]) / judges[0][2]), D["mask"][:1].cuda())
    w = torch.tensor(_verdict_weights({D["moment"][i] for i in train_idx}), dtype=torch.float32).cuda()
    rep["judge train s"] = round(time.time() - t0, 1)

    def judge(X, m):
        s = 0
        with torch.no_grad():
            for model, mu, sd in judges:
                v, t = model((X - mu) / sd * m[..., None], m)
                s = s + (torch.sigmoid(t) @ w) / len(judges)
        return s

    # 2. self-play
    t0 = time.time()
    dash.phase("replay missions", detail=f"{n_rec} recordings through the game director (cached after the first time)")
    miss = missions(n_rec)
    real = _moments(miss)
    moms = augment(real, copies) if copies else real
    dash.kpi("real moments", len(real))
    dash.kpi("moments incl. made-up", len(moms))
    rep["missions"], rep["moments played"] = len(miss), len(moms)
    rep["replay + moments s"] = round(time.time() - t0, 1)
    t0 = time.time()
    S = np.zeros((len(moms), len(ACTIONS)), np.float32)
    dash.phase("self-play on GPU", total=len(moms) * len(ACTIONS), unit="candidates", detail=f"{len(ACTIONS)} moves per moment, rendered + scored")
    for c0, X, m in play(moms):
        n, A = X.shape[:2]
        S[c0:c0 + n] = judge(X.reshape(n * A, TMAX, -1), m.repeat_interleave(A, 0)).view(n, A).cpu().numpy()
        el = time.time() - t0
        dash.step((c0 + n) * A, **{"candidates/s": round((c0 + n) * A / max(el, 1e-6))})
        dash.sample(_sample(moms[c0], S[c0], None))
    torch.cuda.synchronize()
    G._gpu.release()                                          # song spectrograms off the GPU before the director trains
    rep["render + judge s"] = round(time.time() - t0, 2)
    rep["candidates scored"] = int(S.size)
    rep["candidates per second"] = round(S.size / max(1e-6, time.time() - t0))
    best = S.argmax(1)
    rep["judge's favourite move (share of moments)"] = {ACTIONS[a]: round(float((best == a).mean()), 3)
                                                       for a in np.argsort(-np.bincount(best, minlength=len(ACTIONS)))[:6]}
    rep["judge prefers a drop over keep"] = round(float((S[:, 1:].max(1) > S[:, 0]).mean()), 3)
    S_judge = S.copy()

    # 2b. intensity teacher: does the music after the move match what the game calls for? (no human labels)
    if level_weight > 0:
        t0 = time.time()
        dash.phase("intensity teacher", total=len(real) * len(ACTIONS), unit="clips heard",
                   detail="MERT hears each move's audio; does its intensity fit the game's state?")
        Lm = music_levels(real, dash)
        Lg = np.array([game_level(m) for m in moms], np.float32)
        mis = np.abs(Lm[[m["rid"] for m in moms]] - Lg[:, None])                       # (n_moms, A)
        zj = (S - S.mean(1, keepdims=True)) / (S.std() + 1e-6)
        zl = (mis - mis.mean(1, keepdims=True)) / (mis.std() + 1e-6)
        S = zj - level_weight * zl
        best = S.argmax(1)
        rep["intensity teacher s"] = round(time.time() - t0, 1)
        rep["music level vs game level, keep option (corr)"] = round(float(np.corrcoef(Lm[[m["rid"] for m in moms], 0], Lg)[0, 1]), 3)
        rep["combined favourite move (share)"] = {ACTIONS[a]: round(float((best == a).mean()), 3)
                                                  for a in np.argsort(-np.bincount(best, minlength=len(ACTIONS)))[:6]}
        rep["combined prefers a drop over keep"] = round(float((S[:, 1:].max(1) > S[:, 0]).mean()), 3)

    # 3. director: game timeline -> move, from the judge's scores (soft targets)
    t0 = time.time()
    torch.manual_seed(0)
    g = torch.tensor(np.stack([m["game"] for m in moms])).cuda()
    gm = torch.tensor(np.stack([np.arange(TMAX) < m["T"] for m in moms])).cuda()
    mu, sd = g[gm].mean(0), g[gm].std(0) + 1e-3
    tgt = torch.tensor(S).cuda()
    tgt = torch.softmax((tgt - tgt.mean(1, keepdim=True)) / (tgt.std() + 1e-6) * 3.0, 1)
    srcs = sorted({m["src"].split("@")[0] for m in moms})          # hold out whole missions (recordings)
    random.Random(3).shuffle(srcs)
    hold = set(srcs[: max(1, len(srcs) // 5)])
    va = [i for i, m in enumerate(moms) if m["src"].split("@")[0] in hold and not m.get("aug")]
    tr = [i for i, m in enumerate(moms) if m["src"].split("@")[0] not in hold]
    if not va or not tr:                                           # one recording: fall back to a random 10%
        ids = [i for i, m in enumerate(moms)]
        random.Random(3).shuffle(ids)
        va = [i for i in ids[: len(ids) // 10] if not moms[i].get("aug")] or ids[: len(ids) // 10]
        tr = [i for i in ids if i not in set(va)]
    dnet = director_net().cuda()
    opt = torch.optim.AdamW(dnet.parameters(), lr=1e-3, weight_decay=0.05)
    gn = (g - mu) / sd * gm[..., None]
    tr_t, va_t = torch.tensor(tr, device="cuda"), torch.tensor(va, device="cuda")
    dash.phase("Conductor net", total=director_steps, unit="steps", detail="learns the teacher's choices from the game timeline")
    for step in range(director_steps):
        b = tr_t[torch.randint(len(tr_t), (min(256, len(tr)),), device="cuda")]
        loss = -(tgt[b] * torch.log_softmax(dnet(gn[b], gm[b]), 1)).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 25 == 0:
            dnet.eval()
            with torch.no_grad():
                vl = -(tgt[va_t] * torch.log_softmax(dnet(gn[va_t], gm[va_t]), 1)).sum(1).mean()
                agree = (dnet(gn[va_t], gm[va_t]).argmax(1).cpu().numpy() == best[va]).mean()
            k = va[(step // 25) % len(va)]
            dash.net(dnet, gn[k:k + 1], gm[k:k + 1])
            with torch.no_grad():
                pk = torch.softmax(dnet(gn[k:k + 1], gm[k:k + 1]), 1)[0].cpu().numpy()
            dash.sample(_sample(moms[k], S[k], pk))
            dnet.train()
            dash.loss("train", step, float(loss))
            dash.loss("unseen windows", step, float(vl))
            dash.step(step, **{"agrees with teacher (unseen)": round(float(agree), 3)})
    dnet.eval()
    with torch.no_grad():
        pv = dnet(gn[va], gm[va]).argmax(1).cpu().numpy()
    rep["director train s"] = round(time.time() - t0, 1)
    rep["director agrees with the judge's best move (unseen windows)"] = round(float((pv == best[va]).mean()), 3)
    rep["director picks a move the judge scores within 10% of best"] = round(float(np.mean(
        [S[i, p] >= S[i].max() - 0.1 * (S[i].max() - S[i].min()) for i, p in zip(va, pv)])), 3)

    # 4. gate: held-out moments you rated keep vs drop differently
    gi = {}
    for i, m in enumerate(D["moment"]):
        if m in gate:
            gi.setdefault(m, i)
    with torch.no_grad():
        xg = D["x"][[gi[m] for m in sorted(gate)], :, :18].cuda()
        mg = D["mask"][[gi[m] for m in sorted(gate)]].cuda()
        lg = dnet((xg - mu) / sd * mg[..., None], mg).cpu().numpy()
    you_drop = np.array([np.mean(pref[m]["stems_follow"]) > np.mean(pref[m]["keep"]) for m in sorted(gate)])
    dir_drop = lg[:, 1:].max(1) > lg[:, 0]
    # baseline: the training moments' majority (always keep or always drop)
    tr_m = [m for m, v in pref.items() if len(v) == 2 and m not in gate]
    maj = np.mean([np.mean(pref[m]["stems_follow"]) > np.mean(pref[m]["keep"]) for m in tr_m]) > 0.5 if tr_m else False
    # judge on the real clips you heard (same held-out moments)
    real = []
    for m in sorted(gate):
        idx = [i for i, mm in enumerate(D["moment"]) if mm == m and D["kind"][i] in ("keep", "stems_follow")]
        xs, ms = D["x"][idx].cuda(), D["mask"][idx].cuda()
        sc = judge(xs, ms).cpu().numpy()
        kk = [D["kind"][i] for i in idx]
        real.append(np.mean([s for s, k in zip(sc, kk) if k == "stems_follow"]) > np.mean([s for s, k in zip(sc, kk) if k == "keep"]))
    real = np.array(real)
    dash.phase("gate", detail="held-out moments you rated, never trained on")
    rep["gate"] = {"moments": int(len(you_drop)), "you preferred the drop": int(you_drop.sum()),
                   "director agrees with you": round(float((dir_drop == you_drop).mean()), 3),
                   "judge on the real clips agrees with you": round(float((real == you_drop).mean()), 3),
                   f"baseline (always {'drop' if maj else 'keep'}, training majority)": round(float((you_drop == maj).mean()), 3),
                   "always drop": round(float(you_drop.mean()), 3), "always keep": round(float(1 - you_drop.mean()), 3)}
    dash.gate(rep["gate"])
    rep["total s"] = round(time.time() - t_start, 1)
    os.makedirs(os.path.dirname(DIRECTOR), exist_ok=True)
    torch.save({"state": dnet.state_dict(), "mu": mu.cpu(), "sd": sd.cpu(), "actions": ACTIONS}, DIRECTOR)
    json.dump(rep, open(os.path.join(HERE, "cache", "nn", "selftrain_report.json"), "w", encoding="utf-8"), indent=1)
    dash.done()
    return rep


def _sample(mo, scores, probs):
    """One moment for the dashboard: the game timeline, the teacher's score per move, the net's choice."""
    g = mo["game"][: mo["T"]]
    return {"src": mo["src"], "song": mo["key"], "t": [round(i * TICK, 1) for i in range(len(g))],
            "crowd": [round(float(v) * 30, 1) for v in g[:, 10]], "intensity": [round(float(v), 2) for v in g[:, 13]],
            "state": [["calm", "fight", "horde", "boss", "rest"][int(np.argmax(r[:5]))] if r[:5].max() > 0 else "" for r in g],
            "actions": ACTIONS, "teacher": [round(float(v), 3) for v in scores],
            "net": None if probs is None else [round(float(v), 3) for v in probs]}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        from .gpu import job
        with job("selftrain run"):
            n = sys.argv[2] if len(sys.argv) > 2 else "3"
        print(json.dumps(run(None if n == "all" else int(n), copies=int(sys.argv[3]) if len(sys.argv) > 3 else 0,
                             director_steps=int(sys.argv[4]) if len(sys.argv) > 4 else 3000), indent=1))
