"""Teacher checks (2026-12-10). Training-only. Run before a self-training pass so a weak teacher can't steer the net.

  ears     the judge hears MERT-student features. It learns them from the rated clips' real audio, but in self-play
           they come from the GPU renderer. Same rated clips both ways: how close are they?   -> teacher_check.json

  judge    the judge exactly as self-training builds it (5 seeds, transition ratings, MERT ears), cross-validated
           on your rated moments + the transition test half (judge_bench R3)
  all      both, then a verdict: may self-training use the eared judge?   -> teacher_check.json "verdict"

  python -m conductor.nn.teacher_check ears|judge|all

The reward rules (loop, song length, crowd level) can't be scored against your ratings directly: the rated clips
don't carry the mission state they need. They are checked after a pass by shadow_check (outcome numbers).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from .seam import HERE

OUT = os.path.join(HERE, "cache", "nn", "teacher_check.json")
EARS_CAL = os.path.join(HERE, "cache", "nn", "ears_cal.pt")     # render -> real calibration of the student's 48 dims


def _save(key, val):
    d = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
    d[key] = val
    json.dump(d, open(OUT, "w", encoding="utf-8"), indent=1)


def ears(limit: int = 400) -> dict:
    """Render the rated 'keep the song' clips on the GPU (song offset found by loudness, as gpu_render.validate),
    run the MERT student on render and on real audio, and compare tick by tick."""
    import torch
    from . import gpu_render as G
    from .decisions import DATA, TMAX, TICK
    from .mert_student import FEATS, SUB, load_student
    D = torch.load(DATA, weights_only=False)
    SF = torch.load(FEATS, weights_only=False)["moments"].float()
    ans = json.load(open(os.path.join(HERE, "review", "ab", "answers.json"), encoding="utf-8"))
    opts = {}
    for n, a in enumerate(ans):
        if a.get("kind") != "moment":
            continue
        mo = a["moment"]
        for k, clip in enumerate(mo.get("clips") or []):
            jp = os.path.join(HERE, "review", clip[:-4] + ".json")
            if os.path.exists(jp):
                opts[mo["id"] + "|" + str(n), k] = (mo, json.load(open(jp, encoding="utf-8")))
    seen, rows = {}, []
    for i, mid in enumerate(D["moment"]):
        k = seen.get(mid, 0)
        seen[mid] = k + 1
        rows.append((i, mid, k))
    real = D["x"][..., -6:].numpy()
    stu, mu, sd = load_student()
    rec, idx = [], []
    for i, mid, k in rows:
        mo_opts = sorted(kk for (m_, kk) in opts if m_ == mid)
        if k >= len(mo_opts):
            continue
        mo, opt = opts[(mid, mo_opts[k])]
        seg = G._timeline(mo, opt, 0.0)
        ticks = int(real[i, :, 5].sum())
        if seg is None or ticks < 20:
            continue
        ats = [float(a) for a in np.arange(float(mo["pos"]) - 14.0, float(mo["pos"]) + 2.0, 0.2) if a >= 0]
        if not ats:
            continue
        P = G.render_batch([[dict(seg[0], at=a)] for a in ats], TMAX * TICK + 0.5)
        H = G.features_batch(P, TMAX).cpu().numpy()
        cs = [np.corrcoef(h[:ticks, 0], real[i, :ticks, 0])[0, 1] for h in H]
        b = int(np.nanargmax(cs))
        if not np.isfinite(cs[b]) or cs[b] < 0.5:                 # song position not found: skip
            continue
        p = P[b:b + 1]
        nT = max(1, int(p.shape[1] / G.FPS / TICK))
        lx = torch.nn.functional.interpolate(torch.log(p.float().clamp_min(0) + 1e-4).transpose(1, 2), size=nT * SUB,
                                             mode="linear", align_corners=False)
        x = torch.full((1, 80, TMAX * SUB), float(np.log(1e-4)), device="cuda")
        w_ = min(nT, TMAX) * SUB
        x[..., :w_] = lx[..., :w_]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            f = stu((x - mu) / sd).float()[0].cpu().numpy()
        rec.append((f[:ticks], SF[i, :ticks].numpy()))
        idx.append(i)
        if len(rec) >= limit:
            break
    g = np.concatenate([a for a, _ in rec])
    r = np.concatenate([b for _, b in rec])
    corr = [float(np.corrcoef(g[:, j], r[:, j])[0, 1]) for j in range(g.shape[1])]
    r2 = 1 - ((g - r) ** 2).sum() / ((r - r.mean(0)) ** 2).sum()
    # what the judge cares about: per-clip means (does render keep clips apart the way real audio does?)
    gm, rm = np.stack([a.mean(0) for a, _ in rec]), np.stack([b.mean(0) for _, b in rec])
    clip_corr = [float(np.corrcoef(gm[:, j], rm[:, j])[0, 1]) for j in range(gm.shape[1])]
    out = {"clips compared": len(rec), "ticks": int(len(g)),
           "per-tick corr, median of 48 dims": round(float(np.median(corr)), 3),
           "per-tick R2 (render predicts real)": round(float(r2), 3),
           "per-clip mean corr, median of 48 dims": round(float(np.median(clip_corr)), 3),
           "dims with per-clip corr < 0.5": int(sum(c < 0.5 for c in clip_corr))}
    # per-dim linear calibration render -> real, fitted on half the clips, tested on the other half (as the judge's
    # loudness inputs are calibrated); saved for self-play when it helps
    half = np.arange(len(rec)) % 2 == 0
    ga = np.concatenate([a for (a, _), h in zip(rec, half) if h]); ra = np.concatenate([b for (_, b), h in zip(rec, half) if h])
    gb = np.concatenate([a for (a, _), h in zip(rec, half) if not h]); rb = np.concatenate([b for (_, b), h in zip(rec, half) if not h])
    w = ((ga - ga.mean(0)) * (ra - ra.mean(0))).mean(0) / (ga.var(0) + 1e-6)
    c = ra.mean(0) - w * ga.mean(0)
    r2u = 1 - ((gb - rb) ** 2).sum() / ((rb - rb.mean(0)) ** 2).sum()
    r2c = 1 - ((gb * w + c - rb) ** 2).sum() / ((rb - rb.mean(0)) ** 2).sum()
    out["test half R2: raw / calibrated"] = [round(float(r2u), 3), round(float(r2c), 3)]
    gl = np.concatenate([a for a, _ in rec]); rl = np.concatenate([b for _, b in rec])
    wf = ((gl - gl.mean(0)) * (rl - rl.mean(0))).mean(0) / (gl.var(0) + 1e-6)
    torch.save({"w": torch.tensor(wf, dtype=torch.float32), "b": torch.tensor(rl.mean(0) - wf * gl.mean(0), dtype=torch.float32),
                "test R2 raw": float(r2u), "test R2 calibrated": float(r2c)}, EARS_CAL)
    # the verdict that matters: one judge (with ears, all ratings) scores each clip twice - hearing the real audio's
    # student features, and the render's (calibrated). Same verdict?
    from .decisions import _fit
    DJ = dict(D, x=torch.cat([D["x"], SF * D["mask"][..., None]], -1))
    model, jm, js = _fit(DJ, list(range(len(D["y"]))), seed=0)
    Xr = DJ["x"][idx].clone()
    Xg = Xr.clone()
    for n_, (a, _) in enumerate(rec):
        Xg[n_, :len(a), -48:] = torch.from_numpy(a * wf + (rl.mean(0) - wf * gl.mean(0)))
    M = D["mask"][idx].cuda()
    with torch.no_grad():
        sr = model((Xr.cuda() - jm) / js * M[..., None], M)[0].float().cpu().numpy()
        sg = model((Xg.cuda() - jm) / js * M[..., None], M)[0].float().cpu().numpy()
    rk = lambda v: np.argsort(np.argsort(v))
    yv = D["y"].numpy()[idx]
    pr = [(a_, b_) for a_ in range(len(idx)) for b_ in range(len(idx)) if yv[a_] > yv[b_] + 0.3]
    agree = lambda s_: round(float(np.mean([s_[a_] > s_[b_] for a_, b_ in pr])), 3)
    out["judge verdict, real vs rendered ears (rank corr)"] = round(float(np.corrcoef(rk(sr), rk(sg))[0, 1]), 3)
    out["judge orders your Good/Bad pairs right: real ears / rendered ears (seen data, for comparison only)"] = [agree(sr), agree(sg)]
    _save("ears: student on render vs real audio", out)
    return out


def judge() -> dict:
    from .judge_bench import bench
    r = bench("teacher_check: R3 judge as self-training uses it", w_trans=0.5, student=True, seeds=5)
    out = {k: r[k] for k in ("moments: pairs ordered like you", "moments: #1 pick rated Good/Close", "moments: Good vs Bad AUC",
                             "transitions test half: pairs ordered like you")}
    _save("judge (5-fold CV, never-seen ratings)", out)
    return out


R0 = {"moments": 0.564, "transitions": 0.542}                  # the judge without ears or transition ratings


def all_() -> dict:
    e, j = ears(), judge()
    ok_e = e["judge verdict, real vs rendered ears (rank corr)"] >= 0.7
    ok_j = j["moments: pairs ordered like you"] > R0["moments"] and j["transitions test half: pairs ordered like you"] > R0["transitions"]
    v = {"ears hold up on rendered audio (rank corr >= 0.7)": ok_e, "judge beats R0 on both tests": ok_j,
         "self-training judge": "student" if ok_e and ok_j else "off"}
    _save("verdict", v)
    return {"ears": e, "judge": j, "verdict": v}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "ears"
    from .gpu import job
    with job(f"teacher_check {cmd}", need_mb=3000):
        print(json.dumps({"ears": ears, "judge": judge, "all": all_}[cmd](), indent=1), flush=True)
