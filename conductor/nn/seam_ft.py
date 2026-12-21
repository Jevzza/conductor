"""SeamNet v2 - teach it what a GOOD blend is, from your ratings and from Darktide's own score (2026-12-08).

v1 learned from synthetic joins only, so every crossfade looked "wrong" to it. v2 adds labelled transitions:

  yours     ~1000 quad blend options (Good / Close / Bad, or best/worst on the older sets), 362 A/B blend choices,
            and the Moments clips - every clip scored at its seams, clip score = soft-minimum over its seams
  game      600 of Darktide's own transitions (its Wwise rules on its real score) vs a rule-less splice,
            and 600 graded ladders: the game's join < a beat off < wrong fade < half a bar off < mid-phrase < random

Synthetic joins keep training alongside so it does not forget. Your data is split 70 / 10 / 20 by rating record:
10% picks the checkpoint, the last 20% is never touched until the final report (base model vs fine-tuned).

  python -m conductor.nn.seam_ft build        windows for every rated clip + game join -> cache/nn/labeled.pt
  python -m conductor.nn.seam_ft train [steps] fine-tune models/seamnet.pt -> models/seamnet_ft.pt + report
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import random
import sys
import time

import numpy as np

from .seam import HERE, OUT, MODEL, SR, HOP, W, J, N_MELS, Bank, MEL_DIR, _decode, _melspec, _split, build

LAB = os.path.join(OUT, "labeled.pt")
MODEL_FT = os.path.join(HERE, "models", "seamnet_ft.pt")
K = 6                                   # windows per clip
VAL = {"good": 1.0, "close": 0.6, "bad": 0.0}


def _part(key: str) -> str:
    h = int(hashlib.md5(key.encode()).hexdigest(), 16) % 10
    return "test" if h < 2 else "val" if h == 2 else "train"


def _clip_path(c: str):
    for p in (os.path.join(HERE, "review", c), os.path.join(HERE, "review", "ab", c),
              os.path.join(HERE, "review", "ab", "clips", os.path.basename(c))):
        if os.path.exists(p) and p.lower().endswith((".mp3", ".wav", ".flac")):
            return p
    return None


def _nums(x):
    out = []
    for v in (x or []):
        if isinstance(v, (int, float)):
            out.append(float(v))
        elif isinstance(v, dict):
            out += [float(v[k]) for k in ("t0", "t1") if isinstance(v.get(k), (int, float))]
        elif isinstance(v, list):
            out += _nums(v)
    return out


def _windows(mel, path, seams):
    import torch
    y = _decode(path)
    if len(y) < SR * 2:
        return None, None
    dur = len(y) / SR
    seams = sorted({round(s, 2) for s in seams if 0.5 <= s <= dur - 0.5})
    times = list(seams[:K])
    for s in seams:                                       # fill with nearby offsets of the main seams
        for o in (2.0, -2.0, 4.0):
            if len(times) < K and 0.5 <= s + o <= dur - 0.5:
                times.append(s + o)
    if not times:
        times = list(np.linspace(3.0, max(3.0, dur - 3.0), K))
    times = times[:K]
    with torch.no_grad():
        m = mel(torch.from_numpy(y).cuda())              # magnitude: fp16-safe (power overflows fp16)
        T = m.shape[-1]
        xs = []
        for t in times:
            c = int(round(t * SR / HOP))
            idx = torch.arange(c - J, c - J + W, device=m.device).clamp(0, T - 1)
            xs.append(m[:, idx])
        x = torch.zeros(K, N_MELS, W, device=m.device)
        x[:len(xs)] = torch.stack(xs)
    mask = torch.zeros(K, dtype=torch.bool)
    mask[:len(xs)] = True
    return x.half().cpu(), mask


def build_labeled():
    import torch
    mel = _melspec()
    ans = json.load(open(os.path.join(HERE, "review", "ab", "answers.json"), encoding="utf-8"))
    clips, pairs = [], []                # clips: dict(x, mask, y, part, src, tags); pairs: (i, j, part) i preferred
    cache = {}

    def add(c, seams, part, src, y=None, tags=()):
        p = _clip_path(c) if c else None
        if p is None:
            return None
        if p not in cache:
            x, m = _windows(mel, p, seams)
            if x is None:
                cache[p] = None
                return None
            clips.append({"x": x, "mask": m, "y": y, "part": part, "src": src, "tags": list(tags), "path": p})
            cache[p] = len(clips) - 1
        i = cache[p]
        if i is not None and y is not None and clips[i]["y"] is None:
            clips[i]["y"] = y
        return i

    for n, a in enumerate(ans):
        key = str(a.get("at")) + str(n)
        part = _part(key)
        if a.get("kind") == "quad":
            q = a["quad"]
            cl, se = q.get("clips") or [], q.get("seams") or []
            v = a.get("verdict") or {}
            ys = {int(k): VAL[x] for k, x in v.items() if x in VAL}
            if not ys:
                if isinstance(a.get("best"), int):
                    ys[a["best"]] = 1.0
                if isinstance(a.get("worst"), int):
                    ys[a["worst"]] = 0.0
            ids = {k: add(c, _nums(se[k] if k < len(se) else [4.0]) or [4.0], part, "quad", ys.get(k))
                   for k, c in enumerate(cl)}
            good = [k for k, y in ys.items() if y >= 0.99 and ids.get(k) is not None]
            bad = [k for k, y in ys.items() if y <= 0.01 and ids.get(k) is not None]
            pairs += [(ids[g], ids[b], part) for g in good for b in bad]
        elif "pair" in a:
            p = a["pair"]
            ch = a.get("choice")
            ya = {"a": 1.0, "both_good": 1.0}.get(ch, 0.0) if ch in ("a", "b", "both_good", "both_bad") else None
            yb = {"b": 1.0, "both_good": 1.0}.get(ch, 0.0) if ya is not None else None
            ia = add(p.get("clip_a"), _nums(p.get("seams_a")) or [float(p.get("seam") or 4.0)], part, "pair", ya)
            ib = add(p.get("clip_b"), _nums(p.get("seams_b")) or [float(p.get("seam") or 4.0)], part, "pair", yb)
            if ia is not None and ib is not None and ch in ("a", "b"):
                pairs.append((ia, ib, part) if ch == "a" else (ib, ia, part))
        elif a.get("kind") == "moment":
            m = a["moment"]
            cl = m.get("clips") or []
            se, la = m.get("seams") or [], m.get("layers") or []
            v, tg = a.get("verdict") or {}, a.get("tags") or {}
            for k, c in enumerate(cl):
                y = VAL.get(v.get(str(k)))
                tags = tg.get(str(k), [])
                if y is None and not tags:
                    continue
                s = _nums(se[k] if k < len(se) else []) + _nums(la[k] if k < len(la) else [])
                add(c, s, part, "moment", y, tags)
        if n % 50 == 0:
            print(f"ratings {n}/{len(ans)}: {len(clips)} clips, {len(pairs)} pairs", flush=True)

    # Darktide's own transitions
    gdir = os.path.join(HERE, "cache", "game_joins")
    man = json.load(open(os.path.join(gdir, "manifest.json"), encoding="utf-8"))
    gx, gy, gp, lad, lp = [], [], [], [], []
    for m in man:
        part = "test" if m["k"] % 10 < 2 else "val" if m["k"] % 10 == 2 else "train"
        sm = float(m.get("seam", 4.0))
        for lab, name in ((1.0, "good"), (0.0, "bad")):
            p = os.path.join(gdir, f"{name}_{m['k']:04d}.wav")
            if os.path.exists(p):
                x, mk = _windows(mel, p, [sm])
                if x is not None:
                    gx.append(x[0])
                    gy.append(lab)
                    gp.append(part)
        rung = []
        for v in range(6):
            p = os.path.join(gdir, f"rank_{m['k']:04d}_{v}.wav")
            if not os.path.exists(p):
                break
            x, mk = _windows(mel, p, [sm])
            if x is None:
                break
            rung.append(x[0])
        if len(rung) == 6:
            lad.append(torch.stack(rung))
            lp.append(part)
        if m["k"] % 50 == 0:
            print(f"game {m['k']}/{len(man)}", flush=True)
    data = {"clips": clips, "pairs": pairs, "game_x": torch.stack(gx), "game_y": torch.tensor(gy), "game_part": gp,
            "ladder": torch.stack(lad), "ladder_part": lp}
    torch.save(data, LAB)
    summ = {"clips": len(clips), "rated": sum(c["y"] is not None for c in clips), "pairs": len(pairs),
            "game": len(gx), "ladders": len(lad),
            "parts": {p: sum(c["part"] == p for c in clips) for p in ("train", "val", "test")}}
    print(json.dumps(summ), flush=True)
    return summ


# ── fine-tune ────────────────────────────────────────────────────────────────
def _prep(x):
    import torch
    x = torch.log(x.float().square() + 1e-4)          # stored as magnitude -> power
    return x - x.mean(dim=(-2, -1), keepdim=True)


def _clip_scores(net, X, M):
    """X (B,K,80,W) power, M (B,K) mask -> soft-minimum logit over each clip's windows."""
    import torch
    B = X.shape[0]
    lo = net(_prep(X.reshape(B * K, N_MELS, W))[:, None])[0].float().reshape(B, K)
    return -torch.logsumexp(torch.where(M, -lo, torch.full_like(lo, -1e4)), dim=1)


def _evaluate(net, D, part):
    import torch
    from sklearn.metrics import roc_auc_score
    net.eval()
    idx = [i for i, c in enumerate(D["clips"]) if c["part"] == part]
    sc = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(idx), 64):
            b = idx[s:s + 64]
            X = torch.stack([D["clips"][i]["x"] for i in b]).cuda()
            M = torch.stack([D["clips"][i]["mask"] for i in b]).cuda()
            for i, v in zip(b, _clip_scores(net, X, M).cpu().tolist()):
                sc[i] = v
        gi = [i for i, p in enumerate(D["game_part"]) if p == part]
        gs = []
        for s in range(0, len(gi), 128):
            x = D["game_x"][gi[s:s + 128]].cuda()
            gs += net(_prep(x)[:, None])[0].float().cpu().tolist()
        li = [i for i, p in enumerate(D["ladder_part"]) if p == part]
        lad_ok, lad_n = 0, 0
        for i in li:
            s = net(_prep(D["ladder"][i].cuda())[:, None])[0].float().cpu().numpy()
            for a in range(6):
                for b in range(a + 1, 6):
                    lad_ok += s[a] > s[b]
                    lad_n += 1
    net.train()
    out = {}
    gb = [(D["clips"][i]["y"], v) for i, v in sc.items() if D["clips"][i]["y"] in (0.0, 1.0)]
    if len({y for y, _ in gb}) == 2:
        out["Good vs Bad AUC"] = round(float(roc_auc_score([y for y, _ in gb], [v for _, v in gb])), 3)
        out["Good vs Bad n"] = f"{sum(y for y, _ in gb):.0f} vs {sum(1 - y for y, _ in gb):.0f}"
    pr = [(a, b) for a, b, p in D["pairs"] if p == part and a in sc and b in sc]
    if pr:
        out["preferred blend scored higher"] = round(sum(sc[a] > sc[b] for a, b in pr) / len(pr), 3)
        out["pairs n"] = len(pr)
    tg = [(1 if ("seamless" in D["clips"][i]["tags"] or "feels natural" in D["clips"][i]["tags"]) else 0, v)
          for i, v in sc.items() if {"seamless", "feels natural", "clunky transition"} & set(D["clips"][i]["tags"])]
    if len({y for y, _ in tg}) == 2:
        out["smooth vs clunky tag AUC"] = round(float(roc_auc_score([y for y, _ in tg], [v for _, v in tg])), 3)
        out["tags n"] = f"{sum(y for y, _ in tg)} vs {len(tg) - sum(y for y, _ in tg)}"
    gy = D["game_y"][gi].numpy()
    if len(set(gy.tolist())) == 2:
        out["Darktide join vs splice AUC"] = round(float(roc_auc_score(gy, gs)), 3)
    if lad_n:
        out["ladder order right"] = round(float(lad_ok) / lad_n, 3)
    return out


def _score(r):
    """checkpoint pick on the val split: your verdicts and choices count most."""
    v = [r.get("Good vs Bad AUC"), r.get("preferred blend scored higher"), r.get("smooth vs clunky tag AUC")]
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else 0.0


def finetune(steps: int = 6000) -> dict:
    import torch
    from ..train_libs import _game_running, _low_priority
    _low_priority()
    while _game_running():
        print("waiting for Darktide to close", flush=True)
        time.sleep(120)
    D = torch.load(LAB, weights_only=False)
    net = build().cuda()
    net.load_state_dict(torch.load(MODEL, map_location="cuda")["state"])
    base = {p: _evaluate(net, D, p) for p in ("val", "test")}
    print("base model:", json.dumps(base), flush=True)
    keys = [os.path.basename(p)[:-4] for p in glob.glob(os.path.join(MEL_DIR, "*.npy"))]
    bank = Bank(_split(keys)[0])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    rng = random.Random(11)
    tr_c = [i for i, c in enumerate(D["clips"]) if c["part"] == "train" and c["y"] is not None]
    tr_p = [(a, b) for a, b, p in D["pairs"] if p == "train"]
    tr_g = [i for i, p in enumerate(D["game_part"]) if p == "train"]
    tr_l = [i for i, p in enumerate(D["ladder_part"]) if p == "train"]
    best, best_r, hist, t0 = -1.0, None, [], time.time()
    stack = lambda ids: (torch.stack([D["clips"][i]["x"] for i in ids]).cuda(),
                         torch.stack([D["clips"][i]["mask"] for i in ids]).cuda())
    for step in range(1, steps + 1):
        cb = rng.sample(tr_c, 24)
        pb = rng.sample(tr_p, 12)
        gb = rng.sample(tr_g, 32)
        lb = rng.sample(tr_l, 6)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            X, M = stack(cb)
            l_clip = bce(_clip_scores(net, X, M), torch.tensor([D["clips"][i]["y"] for i in cb], device="cuda"))
            Xa, Ma = stack([a for a, _ in pb])
            Xb, Mb = stack([b for _, b in pb])
            d = _clip_scores(net, Xa, Ma) - _clip_scores(net, Xb, Mb)
            l_pair = bce(d, torch.ones_like(d))
            gx = D["game_x"][gb].cuda()
            l_game = bce(net(_prep(gx)[:, None])[0].float(), D["game_y"][gb].float().cuda())
            ls = net(_prep(D["ladder"][lb].cuda().reshape(-1, N_MELS, W))[:, None])[0].float().reshape(len(lb), 6)
            lo, hi = zip(*[(a, b) for a in range(6) for b in range(a + 1, 6)])
            dl = ls[:, list(lo)] - ls[:, list(hi)]
            l_lad = bce(dl, torch.ones_like(dl))
            x, y, k = bank.batch(64, rng)
            l_syn = bce(net(x)[0].float(), y)
            loss = l_clip + l_pair + 0.5 * l_game + 0.5 * l_lad + 0.5 * l_syn
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == steps:
            r = _evaluate(net, D, "val")
            hist.append({"step": step, **r})
            print(f"step {step} loss {loss.item():.3f} val {r} {time.time() - t0:.0f}s", flush=True)
            if _score(r) > best:
                best, best_r = _score(r), r
                torch.save({"state": net.state_dict(), "step": step, "val": r}, MODEL_FT)
    net.load_state_dict(torch.load(MODEL_FT, map_location="cuda", weights_only=False)["state"])
    rep = {"base": base, "finetuned_val": best_r, "finetuned_test": _evaluate(net, D, "test"),
           "best_step": torch.load(MODEL_FT, map_location="cpu", weights_only=False)["step"], "history": hist}
    json.dump(rep, open(os.path.join(OUT, "seam_ft.json"), "w", encoding="utf-8"), indent=1)
    return rep


def report() -> dict:
    """held-out test: base vs fine-tuned (the checkpoint picked on val)."""
    import torch
    D = torch.load(LAB, weights_only=False)
    net = build().cuda()
    net.load_state_dict(torch.load(MODEL, map_location="cuda", weights_only=False)["state"])
    base = _evaluate(net, D, "test")
    ck = torch.load(MODEL_FT, map_location="cuda", weights_only=False)
    net.load_state_dict(ck["state"])
    rep = {"base_test": base, "finetuned_test": _evaluate(net, D, "test"), "best_step": ck["step"], "val": ck["val"]}
    json.dump(rep, open(os.path.join(OUT, "seam_ft.json"), "w", encoding="utf-8"), indent=1, default=float)
    return rep


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    if cmd == "build":
        print(json.dumps(build_labeled(), indent=1))
    elif cmd == "report":
        print(json.dumps(report(), indent=1, default=float))
    elif cmd == "train":
        rep = finetune(int(sys.argv[2]) if len(sys.argv) > 2 else 6000)
        print(json.dumps({k: v for k, v in rep.items() if k != "history"}, indent=1))

