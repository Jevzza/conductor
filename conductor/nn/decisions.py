"""The judge: your trainer ratings, rebuilt as decisions (2026-12-08).

User: "the ones that were pre-recorded and put up as training examples are still valid, and they come with all the
logging data ... we just need to rebuild the pseudo decision-making that the neural net would do."

Every rated Moments option is one decision the music system made during a real mission:
  game     the telemetry strip (0.4 s ticks): game/director state, crowd within 20 m, arrival ETA, kills,
           intensity, tension, presence, level, rest
  action   what the music did at each tick: the option's kind (keep / stems follow / cutmix / learned blend ...),
           which layer move was active (drums+bass only, big part, echo out, impact ...), song changes (seams)
  heard    what came out: loudness and low / mid / high band energy and flux of the rendered clip, per tick
  verdict  your Good / Close / Bad, plus your tags (clunky, late, too calm, great timing ...)

JudgeNet reads the three timelines together and predicts the verdict and the tags. It is scored the way the live
system is used: within each moment, does it rank the options the way you did? 5-fold by moment, never by option.
This judge is the reward for self-training: the director proposes moves on any recorded mission, the judge scores
them, no new ratings needed.

  python -m conductor.nn.decisions build      -> cache/nn/decisions.pt
  python -m conductor.nn.decisions cv         5-fold test vs simple baselines -> cache/nn/judge_cv.json
  python -m conductor.nn.decisions train      final judge on everything -> models/judge.pt
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys

import numpy as np

from .seam import HERE

DATA = os.path.join(HERE, "cache", "nn", "decisions.pt")
MODEL = os.path.join(HERE, "models", "judge.pt")
TICK = 0.4
TMAX = 96                                   # 38.4 s
STATES = ("calm", "fight", "horde", "boss", "rest")
LAYERS = (("rhythm", ("drums + bass only", "peak drums")), ("sparse", ("sparse part", "calm part", "pulled back")),
          ("mid", ("mid part",)), ("big", ("big part", "fight part")), ("echo", ("echo out",)),
          ("hit", ("impact", "stutter", "slam", "stop")), ("hook", ("hook",)), ("riser", ("riser", "build")),
          ("fill", ("fill",)), ("tape", ("tape stop",)), ("filter", ("filter dip", "muffled")),
          ("blend", ("blend",)))
KINDS = ("keep", "stems_follow", "stems_remix_bold", "cutmix", "rest", "dj", "live", "stems_remix", "hit_in",
         "microlull_strip", "learned", "silent", "fade_in", "quick_as_long", "learned_live", "learned_long")
VAL = {"good": 1.0, "close": 0.6, "bad": 0.0}
TAGS = ("better transition possible", "too calm", "great timing", "right energy", "clearly reacts", "fits the action",
        "clunky transition", "wrong moment", "can't hear it react", "late / missed the action", "great transition",
        "wrong song", "wrong energy", "hits with the action", "seamless", "feels natural", "wrong part of the song",
        "too intense", "blended too quickly", "great song for this", "shouldn't be silent", "overdone / gimmicky")


def _num(v, d=0.0):
    try:
        return float(v) if v is not None else d
    except (TypeError, ValueError):
        return d


def _game(strip, T):
    g = np.zeros((T, 14), np.float32)
    n = min(T, len(strip.get("t") or []))
    for i in range(n):
        gs, ds = (strip.get("game") or [None] * n)[i], (strip.get("director") or [None] * n)[i]
        for k, s in enumerate(STATES):
            g[i, k] = float(gs == s)
            g[i, 5 + k] = float(ds == s)
        g[i, 10] = min(_num((strip.get("foe20") or [0] * n)[i]) / 30.0, 1.5)
        eta = (strip.get("eta5") or [None] * n)[i]
        g[i, 11] = 1.0 if eta is None else min(_num(eta, 30) / 30.0, 1.0)
        g[i, 12] = min(_num((strip.get("kills") or [0] * n)[i]) / 10.0, 2.0)
        g[i, 13] = _num((strip.get("intensity") or [0] * n)[i])
    extra = np.zeros((T, 4), np.float32)
    for j, key in enumerate(("tension", "presence", "level", "rest")):
        arr = strip.get(key) or []
        for i in range(min(T, len(arr))):
            extra[i, j] = _num(arr[i])
    return np.concatenate([g, extra], 1)                      # (T, 18)


def _action(route, seams, label, T):
    a = np.zeros((T, len(LAYERS) + 2 + len(KINDS) + 1), np.float32)
    t = np.arange(T) * TICK
    for L in route.get("layers") or []:
        nm = (L.get("name") or "").lower()
        for k, (_, keys) in enumerate(LAYERS):
            if any(x in nm for x in keys):
                a[(t >= _num(L.get("t0")) - 1e-6) & (t < _num(L.get("t1"), 1e9)), k] = 1.0
    for s in seams[1:] if seams else []:                       # seams[0] is the moment itself, not a change
        a[np.abs(t - _num(s)) <= TICK / 2 + 1e-6, len(LAYERS)] = 1.0
    if route.get("steps"):
        a[:, len(LAYERS) + 1] = 1.0                            # this option changes song
    kind = route.get("kind")
    if kind in KINDS:
        a[:, len(LAYERS) + 2 + KINDS.index(kind)] = 1.0
    else:
        a[:, -1] = 1.0                                         # older sets: no kind recorded
    return a


def _heard(path, T):
    sr, hop = 22050, int(22050 * TICK)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"],
                         capture_output=True).stdout
    y = np.frombuffer(raw, np.float32)
    h = np.zeros((T, 6), np.float32)
    prev = None
    for i in range(min(T, len(y) // hop)):
        x = y[i * hop:(i + 1) * hop]
        X = np.abs(np.fft.rfft(x * np.hanning(len(x))))
        f = np.fft.rfftfreq(len(x), 1 / sr)
        band = lambda lo, hi: 10 * np.log10(np.mean(X[(f >= lo) & (f < hi)] ** 2) + 1e-10)
        h[i, 0] = 10 * np.log10(np.mean(x ** 2) + 1e-10)
        h[i, 1], h[i, 2], h[i, 3] = band(20, 200), band(200, 2000), band(2000, 10000)
        h[i, 4] = 0.0 if prev is None else float(np.mean(np.maximum(0, np.log1p(X) - np.log1p(prev))))
        h[i, 5] = 1.0                                          # tick has audio
        prev = X
    h[:, :4] = np.where(h[:, 5:6] > 0, (h[:, :4] + 30) / 30, 0)
    return h


def build() -> dict:
    import torch
    ans = json.load(open(os.path.join(HERE, "review", "ab", "answers.json"), encoding="utf-8"))
    X, M, Y, TG, MID, KIND = [], [], [], [], [], []
    for n, a in enumerate(ans):
        if a.get("kind") != "moment":
            continue
        mo = a["moment"]
        sp = os.path.join(HERE, "review", mo.get("strip") or "")
        if not os.path.exists(sp):
            continue
        strip = json.load(open(sp, encoding="utf-8"))
        T = min(TMAX, len(strip.get("t") or []))
        if T < 10:
            continue
        g = _game(strip, TMAX)
        for k, clip in enumerate(mo.get("clips") or []):
            v = (a.get("verdict") or {}).get(str(k))
            if v not in VAL:
                continue
            cp = os.path.join(HERE, "review", clip)
            jp = cp[:-4] + ".json"
            if not (os.path.exists(cp) and os.path.exists(jp)):
                continue
            d = json.load(open(jp, encoding="utf-8"))
            act = _action(d.get("route") or {}, d.get("seams") or [], "", TMAX)
            hr = _heard(cp, TMAX)
            X.append(np.concatenate([g, act, hr], 1))
            m = np.zeros(TMAX, bool)
            m[:T] = True
            M.append(m)
            Y.append(VAL[v])
            tg = set((a.get("tags") or {}).get(str(k), []))
            TG.append([float(t in tg) for t in TAGS])
            MID.append(mo["id"] + "|" + str(n))
            KIND.append((d.get("route") or {}).get("kind") or "none")
        print(f"{len(Y)} options", flush=True) if len(Y) % 100 == 0 else None
    data = {"x": torch.tensor(np.stack(X)), "mask": torch.tensor(np.stack(M)), "y": torch.tensor(Y),
            "tags": torch.tensor(TG), "moment": MID, "kind": KIND, "tag_names": TAGS}
    torch.save(data, DATA)
    return {"options": len(Y), "moments": len(set(MID)), "features": int(data["x"].shape[-1]),
            "good": int(sum(y == 1.0 for y in Y)), "close": int(sum(y == 0.6 for y in Y)), "bad": int(sum(y == 0.0 for y in Y))}


# ── JudgeNet ─────────────────────────────────────────────────────────────────
def net(F: int, d: int = 96):
    import torch
    import torch.nn as nn

    class Judge(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(F, d), nn.GELU(), nn.Dropout(0.2))
            self.conv = nn.Conv1d(d, d, 5, padding=2)              # local timing: a move vs what the game just did
            self.pos = nn.Parameter(torch.zeros(1, TMAX, d))
            layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.2, batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.att = nn.Linear(d, 1)
            self.v = nn.Linear(d, 1)
            self.t = nn.Linear(d, len(TAGS))

        def forward(self, x, m):
            h = self.inp(x)
            h = h + self.conv(h.transpose(1, 2)).transpose(1, 2)
            h = self.tf(h + self.pos, src_key_padding_mask=~m)
            w = self.att(h).squeeze(-1).masked_fill(~m, -1e4)
            z = (torch.softmax(w, 1)[..., None] * h).sum(1)
            return self.v(z).squeeze(-1), self.t(z)
    return Judge()


def _fit(D, tr, steps=600, seed=0, batch=256, cb=None, extra=None, crop=False):
    """All data, indices and pair lists live on the GPU; each step is one forward over options + pair ends together
    (2026-12-08: the old loop sampled 64 at a time in Python and spent most of its time on the CPU).
    extra = (x, mask, pairs, weight): more rated (better, worse) pairs in the same timeline encoding, e.g. the
    transition quads/pairs (training half) - plan stage R1. Pairs may carry a weight: (better, worse, w).
    crop: SURF temporal cropping (plan stage R4) - each example sees a random window of 50-100 % of its ticks;
    both ends of a pair get the same window."""
    import torch
    torch.manual_seed(seed)
    x, m, y, tg = D["x"].cuda(), D["mask"].cuda(), D["y"].cuda(), D["tags"].cuda()
    tr_t = torch.tensor(tr, device="cuda")
    mu = x[tr_t][m[tr_t]].mean(0)
    sd = x[tr_t][m[tr_t]].std(0) + 1e-3
    xn = (x - mu) / sd * m[..., None]
    model = net(x.shape[-1]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    by_m = {}
    for i in tr:
        by_m.setdefault(D["moment"][i], []).append(i)
    yl = D["y"].tolist()
    pairs = torch.tensor([(i, j) for ids in by_m.values() for i in ids for j in ids if yl[i] > yl[j] + 0.3] or [(0, 0)],
                         device="cuda")
    npair = batch // 2
    if extra is not None:
        ex_x, ex_m, ex_p, ex_w = extra
        ex_m = ex_m.cuda()
        ex_xn = torch.cat([((ex_x[k:k + 4096].cuda().float() - mu) / sd * ex_m[k:k + 4096, :, None]).half()
                           for k in range(0, len(ex_x), 4096)]) if len(ex_x) else ex_x.cuda()
        ex_p = torch.as_tensor([tuple(p) + (1.0,) * (3 - len(p)) for p in ex_p], dtype=torch.float32, device="cuda")
    ar = torch.arange(m.shape[1], device="cuda")

    def cropm(mm, n):
        """Random windows (50-100 % of the live ticks) for n rows; mm (n, T) live masks."""
        T = mm.sum(1).clamp_min(1).float()
        L = (T * (0.5 + 0.5 * torch.rand(n, device="cuda"))).long().clamp_min(1)
        s0 = (torch.rand(n, device="cuda") * (T - L.float() + 1)).long()
        return mm & (ar[None] >= s0[:, None]) & (ar[None] < (s0 + L)[:, None])
    for step in range(steps):
        b = tr_t[torch.randint(len(tr_t), (batch,), device="cuda")]
        pb = pairs[torch.randint(len(pairs), (npair,), device="cuda")]
        idx = torch.cat([b, pb[:, 0], pb[:, 1]])
        mi = m[idx]
        if crop:
            cw = cropm(mi[:batch], batch)
            cp = cropm(mi[batch:batch + npair] & mi[batch + npair:], npair)
            mi = torch.cat([cw, mi[batch:batch + npair] & cp | (mi[batch:batch + npair] & ~cp.any(1, keepdim=True)),
                            mi[batch + npair:] & cp | (mi[batch + npair:] & ~cp.any(1, keepdim=True))])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v, t = model(xn[idx] * mi[..., None], mi)
        v, t = v.float(), t.float()
        vb, vi, vj = v[:batch], v[batch:batch + npair], v[batch + npair:]
        loss = bce(vb, y[b]) + 0.5 * bce(t[:batch], tg[b]) + bce(vi - vj, torch.ones_like(vi))
        if extra is not None and len(ex_p) and ex_w > 0:
            qb = ex_p[torch.randint(len(ex_p), (npair,), device="cuda")]
            qa_, qb_, qw = qb[:, 0].long(), qb[:, 1].long(), qb[:, 2]
            ma, mb_ = ex_m[qa_], ex_m[qb_]
            if crop:
                cp = cropm(ma & mb_, npair)
                has = cp.any(1, keepdim=True)
                ma, mb_ = torch.where(has, ma & cp, ma), torch.where(has, mb_ & cp, mb_)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                va, _ = model(ex_xn[qa_].float() * ma[..., None], ma)
                vb2, _ = model(ex_xn[qb_].float() * mb_[..., None], mb_)
            loss = loss + ex_w * (qw * bce(va.float() - vb2.float(), torch.ones_like(va.float()), reduction="none")).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if cb is not None and step % 20 == 0:
            cb(step, float(loss.detach()))
    model.eval()
    return model, mu, sd


def _scores(model, mu, sd, D, idx):
    import torch
    with torch.no_grad():
        x, m = D["x"][idx].cuda(), D["mask"][idx].cuda()
        v, t = model((x - mu) / sd * m[..., None], m)
    return v.cpu().numpy(), torch.sigmoid(t).cpu().numpy()


def _metrics(D, idx, s):
    from sklearn.metrics import roc_auc_score
    y = D["y"][idx].numpy()
    gb = [(y[k], s[k]) for k in range(len(idx)) if y[k] in (0.0, 1.0)]
    out = {"Good vs Bad AUC": round(float(roc_auc_score([a for a, _ in gb], [b for _, b in gb])), 3)}
    by_m = {}
    for k, i in enumerate(idx):
        by_m.setdefault(D["moment"][i], []).append(k)
    ok = n = top_good = top_n = 0
    for ks in by_m.values():
        for a in ks:
            for b in ks:
                if y[a] > y[b] + 0.3:
                    ok += s[a] > s[b]
                    n += 1
        if len(ks) > 1 and max(y[k] for k in ks) > 0.5:
            top = max(ks, key=lambda k: s[k])
            top_good += y[top] >= 0.6
            top_n += 1
    out["within-moment pairs ranked like you"] = round(ok / n, 3) if n else None
    out["its #1 pick is one you rated Good/Close"] = round(top_good / top_n, 3) if top_n else None
    out["pairs n"], out["moments n"] = n, top_n
    return out


def cv(folds: int = 5, seeds: int = 3, D=None, save: bool = True) -> dict:
    import torch
    D = torch.load(DATA, weights_only=False) if D is None else D
    mids = sorted(set(D["moment"]))
    random.Random(42).shuffle(mids)
    fold = {mm: k % folds for k, mm in enumerate(mids)}
    s_net = np.zeros(len(D["y"]))
    s_kind = np.zeros(len(D["y"]))
    s_tags = np.zeros((len(D["y"]), len(TAGS)))
    for f in range(folds):
        tr = [i for i, mm in enumerate(D["moment"]) if fold[mm] != f]
        te = [i for i, mm in enumerate(D["moment"]) if fold[mm] == f]
        acc = np.zeros(len(te))
        tacc = np.zeros((len(te), len(TAGS)))
        for sd_ in range(seeds):                               # a small ensemble: steadier with 600 examples
            model, mu, sd = _fit(D, tr, seed=sd_)
            v, t = _scores(model, mu, sd, D, te)
            acc += v / seeds
            tacc += t / seeds
        s_net[te] = acc
        s_tags[te] = tacc
        # baseline: how good each option KIND was in the training folds (what a lookup table knows)
        kr = {}
        for i in tr:
            kr.setdefault(D["kind"][i], []).append(float(D["y"][i]))
        prior = float(np.mean([float(D["y"][i]) for i in tr]))
        for i in te:
            s_kind[i] = np.mean(kr.get(D["kind"][i], [prior]))
        print(f"fold {f + 1}/{folds} done", flush=True)
    idx = list(range(len(D["y"])))
    from sklearn.metrics import roc_auc_score
    tag_auc = {}
    T = D["tags"].numpy()
    for k, name in enumerate(TAGS):
        if 10 <= T[:, k].sum() <= len(T) - 10:
            tag_auc[name] = round(float(roc_auc_score(T[:, k], s_tags[:, k])), 3)
    rep = {"options": len(idx), "moments": len(mids),
           "JudgeNet (5-fold, unseen moments)": _metrics(D, idx, s_net),
           "baseline: option kind's average rating": _metrics(D, idx, s_kind + 1e-6 * np.random.RandomState(0).rand(len(idx))),
           "tag AUCs (JudgeNet)": dict(sorted(tag_auc.items(), key=lambda kv: -kv[1]))}
    if save:
        json.dump(rep, open(os.path.join(HERE, "cache", "nn", "judge_cv.json"), "w", encoding="utf-8"), indent=1)
        np.savez(os.path.join(HERE, "cache", "nn", "judge_oof.npz"), verdict=s_net, tags=s_tags, kind=s_kind)
    rep["_oof"] = {"verdict": s_net, "tags": s_tags}
    return rep


def train() -> dict:
    import torch
    D = torch.load(DATA, weights_only=False)
    idx = list(range(len(D["y"])))
    models = []
    for s in range(5):
        model, mu, sd = _fit(D, idx, seed=s)
        models.append(model.state_dict())
    torch.save({"states": models, "mu": mu.cpu(), "sd": sd.cpu(), "F": int(D["x"].shape[-1]), "tags": TAGS}, MODEL)
    return {"saved": MODEL, "ensemble": len(models), "options": len(idx)}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "cv"
    from .gpu import job
    with job(f"judge {cmd}"):
        r = {"build": build, "cv": cv, "train": train}[cmd]()
    r.pop("_oof", None)
    print(json.dumps(r, indent=1))
