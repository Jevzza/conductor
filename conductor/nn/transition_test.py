"""Test-only: the Conductor net on your older transition ratings - quads (best/worst of 4) and A/B pairs.

Each rated option is built exactly like the trainer data: the audio you heard (its clip), the move's action
encoding, and a game timeline made from the set's context ("Horde -> Calm": the game switches state just before the
join). The net only sees the game up to the decision, as live. Never used for training.

  python -m conductor.nn.transition_test
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from .seam import HERE
from .decisions import TMAX, TICK, _action, _heard
from . import gpu_render as G
from .conductor_net import MODEL, DEC, match, conductor_net

ITEMS = os.path.join(HERE, "cache", "nn", "transition_test.pt")
OUT = os.path.join(HERE, "cache", "nn", "transition_test.json")
STATE = {"Calm": 0, "Fight": 1, "Horde": 2, "Boss": 3}
#                crowd  kills  intensity
FEEL = {"Calm": (0.05, 0.0, 0.1), "Fight": (0.35, 0.4, 0.5), "Horde": (1.0, 1.2, 0.9), "Boss": (0.7, 0.8, 1.0)}
T_LIVE = 76                                   # 30 s strips, as the trainer moments


def _context_game(ctx: str):
    a, b = [s.strip() for s in ctx.replace("→", "->").split("->")]
    g = np.zeros((TMAX, 18), np.float32)
    d = int(DEC / TICK) - 1
    for i in range(T_LIVE):
        s = a if i < d else b
        g[i, STATE[s]] = g[i, 5 + STATE[s]] = 1.0
        g[i, 10], g[i, 12], g[i, 13] = FEEL[s]
        g[i, 11] = 1.0
        g[i, 14], g[i, 15], g[i, 16] = FEEL[s][2], 1.0, FEEL[s][2]
    return g


def _option(ctx, opt, clip, seams):
    off = DEC - seams[0]
    k = int(round(off / TICK))
    h = _heard(os.path.join(HERE, "review", clip), TMAX)
    h = np.concatenate([np.zeros((k, 6), np.float32), h[:TMAX - k]]) if k >= 0 else np.concatenate([h[-k:], np.zeros((-k, 6), np.float32)])
    route = {"steps": opt.get("steps") or ([{"b": opt["b"]}] if opt.get("b") and opt.get("b") != opt.get("a") else [])}
    act = _action(route, [s + off for s in seams], "", TMAX)
    x = np.concatenate([_context_game(ctx), act, h], 1)
    ka, kb = G.key_for(opt.get("a") or ""), G.key_for(opt.get("b") or "")
    return x, (match(ka, kb) if ka else [1.0, 0, 0, 0, 0])


def build():
    import torch
    ans = json.load(open(os.path.join(HERE, "review", "ab", "answers.json"), encoding="utf-8"))
    X, E, sets = [], [], []
    for a in ans:
        try:
            if a.get("kind") == "quad" and a.get("best") not in (None, "None"):
                q = a["quad"]
                ids = []
                for opt, clip, sm in zip(q["options"], q["clips"], q.get("seams") or []):
                    if not os.path.exists(os.path.join(HERE, "review", clip)):
                        raise FileNotFoundError(clip)
                    x, e = _option(q["context"], opt, clip, list(sm))
                    ids.append(len(X))
                    X.append(x)
                    E.append(e)
                sets.append({"kind": "quad", "context": q["context"], "ids": ids, "best": int(a["best"]),
                             "worst": int(a["worst"]) if a.get("worst") not in (None, "None") else None,
                             "old_pick": q.get("model_pick")})
            elif a.get("kind") is None and a.get("choice") in ("a", "b") and not (a.get("pair") or {}).get("unsure"):
                p = a["pair"]
                ids = []
                for s in ("a", "b"):
                    clip = p[f"clip_{s}"]
                    if not os.path.exists(os.path.join(HERE, "review", clip)):
                        raise FileNotFoundError(clip)
                    x, e = _option(p["context"], p[s], clip, [float(p.get("seam") or 6)])
                    ids.append(len(X))
                    X.append(x)
                    E.append(e)
                sets.append({"kind": "pair", "context": p["context"], "ids": ids, "best": 0 if a["choice"] == "a" else 1})
        except (FileNotFoundError, KeyError, ValueError):
            continue
        if len(sets) % 100 == 0:
            print(f"{len(sets)} sets", flush=True)
    torch.save({"x": torch.tensor(np.stack(X)), "e": torch.tensor(np.array(E, np.float32)), "sets": sets}, ITEMS)
    return len(sets)


def clip_items():
    """(clip path, tick offset) for every item, in build() order - for features computed from the clip audio."""
    ans = json.load(open(os.path.join(HERE, "review", "ab", "answers.json"), encoding="utf-8"))
    out = []
    k = lambda seams: int(round((DEC - seams[0]) / TICK))
    for a in ans:
        try:
            if a.get("kind") == "quad" and a.get("best") not in (None, "None"):
                q = a["quad"]
                its = []
                for opt, clip, sm in zip(q["options"], q["clips"], q.get("seams") or []):
                    if not os.path.exists(os.path.join(HERE, "review", clip)):
                        raise FileNotFoundError(clip)
                    its.append((os.path.join(HERE, "review", clip), k(list(sm))))
                out += its
            elif a.get("kind") is None and a.get("choice") in ("a", "b") and not (a.get("pair") or {}).get("unsure"):
                p = a["pair"]
                its = []
                for s in ("a", "b"):
                    clip = p[f"clip_{s}"]
                    if not os.path.exists(os.path.join(HERE, "review", clip)):
                        raise FileNotFoundError(clip)
                    its.append((os.path.join(HERE, "review", clip), k([float(p.get("seam") or 6)])))
                out += its
        except (FileNotFoundError, KeyError, ValueError):
            continue
    return out


def half(i: int) -> str:
    """Stable 50/50 split of the rated transition sets: 'train' (teacher + anchors) or 'test' (never trained on)."""
    return "test" if (i * 2654435761 % 2 ** 32) % 2 else "train"


def set_pairs(sets, which: str):
    """(better, worse) item indices from the quads/pairs in one half."""
    out = []
    for i, s in enumerate(sets):
        if half(i) != which:
            continue
        ids = s["ids"]
        out += [(ids[s["best"]], ids[j]) for j in range(len(ids)) if j != s["best"]]
        if s["kind"] == "quad" and s.get("worst") is not None:
            out += [(ids[j], ids[s["worst"]]) for j in range(len(ids)) if j not in (s["best"], s["worst"])]
    return out


def test(model_path: str = MODEL, which: str = "all") -> dict:
    import torch
    if not os.path.exists(ITEMS):
        build()
    d = torch.load(ITEMS, weights_only=False)
    ck = torch.load(model_path, map_location="cuda", weights_only=False)
    ne = ck.get("ne", 5)
    net = conductor_net(ck["F"], ne=ne).cuda()
    net.load_state_dict(ck["state"], strict=False)            # 2026-12-10: nets with/without the stem head
    net.eval()
    x, e = d["x"].cuda(), d["e"].cuda()
    if e.shape[-1] < ne:                                      # 2026-12-10: the "song due" input; these clips aren't due
        e = torch.cat([e, torch.full((len(e), ne - e.shape[-1]), -2.0, device="cuda")], -1)
    m = torch.zeros(len(x), TMAX, dtype=torch.bool, device="cuda")
    m[:, :T_LIVE] = True
    past = torch.ones(TMAX, ck["F"], device="cuda")
    past[int(DEC / TICK) + 1:, :18] = 0.0
    xn = (x - ck["mu"].cuda()) / ck["sd"].cuda() * m[..., None] * past
    with torch.no_grad():
        sc = torch.cat([net(xn[k:k + 256], m[k:k + 256], e[k:k + 256]) for k in range(0, len(x), 256)]).cpu().numpy()
    rng = np.random.default_rng(0)
    ok = n = 0
    q_best = q_old = q_cnt = 0
    p_ok = p_n = 0
    by_ctx = {}
    for i, s in enumerate(d["sets"]):
        if which != "all" and half(i) != which:
            continue
        v = sc[s["ids"]]
        better = [(s["best"], j) for j in range(len(v)) if j != s["best"]]
        if s["kind"] == "quad" and s.get("worst") is not None:
            better += [(j, s["worst"]) for j in range(len(v)) if j not in (s["best"], s["worst"])]
        good = sum(v[a] > v[b] for a, b in better)
        ok += good
        n += len(better)
        c = by_ctx.setdefault(s["context"].replace("→", "->"), [0, 0])
        c[0] += good
        c[1] += len(better)
        if s["kind"] == "quad":
            q_cnt += 1
            q_best += int(np.argmax(v) == s["best"])
            q_old += int(s.get("old_pick") == s["best"])
        else:
            p_n += 1
            p_ok += int(np.argmax(v) == s["best"])
    rep = {"model": os.path.basename(model_path), "half": which, "human pairs": n,
           "Conductor net: pairs ordered like you": round(ok / max(1, n), 3), "chance": 0.5,
           "quads": q_cnt, "quads: net's pick = your best": round(q_best / max(1, q_cnt), 3),
           "quads: old model's pick = your best": round(q_old / max(1, q_cnt), 3), "quads: chance": 0.25,
           "A/B pairs": p_n, "A/B pairs: net agrees": round(p_ok / max(1, p_n), 3),
           "by context (pairs right / total)": {k: f"{v[0]}/{v[1]} = {v[0] / max(1, v[1]):.2f}" for k, v in
                                                sorted(by_ctx.items(), key=lambda kv: -kv[1][1])}}
    json.dump(rep, open(OUT.replace(".json", f"_{which}.json"), "w", encoding="utf-8"), indent=1)
    return rep


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from .gpu import job
    with job("transition_test", need_mb=2000):
        if len(sys.argv) > 1 and sys.argv[1] == "build":
            print(build(), "sets")
        else:
            print(json.dumps(test(sys.argv[1] if len(sys.argv) > 1 else MODEL, sys.argv[2] if len(sys.argv) > 2 else "all"),
                             indent=1, ensure_ascii=False))
