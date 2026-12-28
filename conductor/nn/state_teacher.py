"""State teacher (2026-12-08): what game state does this music sound like? Learned with no human labels.

Darktide's composers decided which music plays in which game state. The decoded score (ModdingResources/music_bnk:
state_rules.json + music.bnk.txt + music_wav) gives, for every rule, the node the game plays when the combat state
becomes boss / horde_high / horde_low / normal / none. Every leaf segment under that node is rendered from the
game's own audio, cut into 6 s windows, described by MERT (training-only teacher) and a small classifier learns
P(state | music). Applied to all library songs it labels every section of every song - no human rating anywhere.

  python -m conductor.nn.state_teacher build     game music windows -> MERT -> cache/nn/state_game.pt
  python -m conductor.nn.state_teacher train     classifier (CV by segment) -> models/state_teacher.pt
  python -m conductor.nn.state_teacher songs     label every library song, per 3 s -> cache/nn/state_songs.pt
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import Counter, defaultdict

import numpy as np

from .seam import HERE

MR = os.environ.get("DARKTIDE_MODDING_RESOURCES",
                    os.path.join(os.path.dirname(HERE), "steam", "steamapps", "common", "Warhammer 40,000 DARKTIDE", "ModdingResources"))
STATES = ("calm", "horde", "boss")              # v2: the game's none / horde_low+high / boss (normal has no own music)
_MAP = {"0": "calm", "none": "calm", "horde_low": "horde", "horde_high": "horde", "boss": "boss"}
SR = 24000
WIN, HOP_S = 4.0, 1.0
GAME = os.path.join(HERE, "cache", "nn", "state_game.pt")
MODEL = os.path.join(HERE, "models", "state_teacher.pt")
SONGS = os.path.join(HERE, "cache", "nn", "state_songs.pt")


def _wr():
    need = [os.path.join(MR, "music_bnk", n) for n in ("music.bnk.txt", "state_rules.json")] + [os.path.join(MR, "music_wav")]
    gone = [p for p in need if not os.path.exists(p)]
    if gone:                                                 # (build only: training reads models/state_teacher.pt, made from it)
        raise SystemExit("state_teacher build: the decoded game score is not here: " + ", ".join(gone)
                         + " (DARKTIDE_MODDING_RESOURCES = the folder that holds music_bnk and music_wav)")
    os.environ.setdefault("DARKTIDE_MODDING_RESOURCES", MR)
    sys.path.insert(0, os.path.join(HERE, "tools"))
    import importlib
    import wwise_render
    importlib.reload(wwise_render)
    return wwise_render


def labelled_segments():
    """{segment id: state} for in-mission combat states (segments claimed by two states are dropped)."""
    W = _wr()
    segs, tracks, ranseq = W.parse()
    rules = json.load(open(os.path.join(MR, "music_bnk", "state_rules.json")))
    votes = defaultdict(Counter)
    for r in rules:
        if not isinstance(r.get("dst"), list) or r.get("dst_id") in (-1, None):
            continue
        for d in r["dst"]:
            if d.get("music_game_state") == "mission" and d.get("music_combat") in _MAP:
                for s in W.leaf_segments(r["dst_id"], segs, ranseq):
                    votes[s][_MAP[d["music_combat"]]] += 1
    lab = {s: c.most_common(1)[0][0] for s, c in votes.items() if len(c) == 1}
    return lab, segs, tracks, W


def _windows(y, sr_in):
    import librosa
    m = y.mean(1) if y.ndim == 2 else y
    m = librosa.resample(m, orig_sr=sr_in, target_sr=SR).astype(np.float32)
    n, h = int(WIN * SR), int(HOP_S * SR)
    if len(m) < n:
        m = np.pad(m, (0, n - len(m)))
    return [m[i:i + n] for i in range(0, len(m) - n + 1, h) if np.sqrt(np.mean(m[i:i + n] ** 2)) > 1e-3]


def _embed(model, wins, batch=16):
    """MERT layers 3 and 12, mean over the window -> (n, 1536)."""
    import torch
    out = []
    for k in range(0, len(wins), batch):
        x = torch.tensor(np.stack(wins[k:k + batch])).cuda()
        x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-7)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            hs = model(x.half(), output_hidden_states=True).hidden_states
        out.append(torch.cat([hs[3].float().mean(1), hs[12].float().mean(1)], -1).cpu())
    return torch.cat(out) if out else torch.zeros(0, 1536)


def build() -> dict:
    import torch
    from .mert import load
    from .gpu import release
    lab, segs, tracks, W = labelled_segments()
    rng = random.Random(0)
    model = load()
    X, Y, G = [], [], []
    for n, (sid, st) in enumerate(sorted(lab.items())):
        y, z = W.render_segment(segs[sid], tracks, rng)
        if y is None or len(y) < W.SR * 1.5:
            continue
        wins = _windows(y, W.SR)
        if not wins:
            continue
        E = _embed(model, wins)
        X.append(E)
        Y += [STATES.index(st)] * len(E)
        G += [sid] * len(E)
        if n % 20 == 0:
            print(f"{n}/{len(lab)} segments, {sum(len(e) for e in X)} windows", flush=True)
    del model
    release()
    D = {"x": torch.cat(X), "y": torch.tensor(Y), "seg": torch.tensor(G), "states": STATES}
    torch.save(D, GAME)
    return {"segments": len(set(G)), "windows": len(Y), "per state": {s: int((D["y"] == i).sum()) for i, s in enumerate(STATES)}}


LEVEL_GAME = {"calm": 0, "horde": 3, "boss": 4}
LEVEL_ROLE = {"explore": 0, "build": 1, "skirmish": 2, "horde": 3, "peak": 4}
LEVELS = ("calm / explore", "build", "skirmish", "horde", "peak / boss")


def build_roles() -> dict:
    """Your existing Song Map labels (cache/roles: section -> explore/build/skirmish/horde/peak), as MERT windows.
    Reused as they are - no new rating."""
    import torch
    from .mert import load
    from .gpu import release
    from .gpu_render import key_for
    from .wave import WAV_DIR
    lab = json.load(open(os.path.join(HERE, "cache", "roles", "labels.json"), encoding="utf-8"))["sections"]
    secs = {s["id"]: s for s in json.load(open(os.path.join(HERE, "cache", "roles", "songmap_sections.json"), encoding="utf-8"))}
    model = load()
    X, Y, G = [], [], []
    n, h = int(WIN * SR), int(HOP_S * SR)
    for sid, role in sorted(lab.items()):
        if role not in LEVEL_ROLE or sid not in secs:
            continue
        sc = secs[sid]
        k = key_for(sc["song"])
        if k is None or not os.path.exists(os.path.join(WAV_DIR, k + ".npy")):
            continue
        y = np.load(os.path.join(WAV_DIR, k + ".npy"), mmap_mode="r")
        a0, a1 = int(sc["start"] * SR), int(sc["end"] * SR)
        m = np.asarray(y[:, a0:a1], dtype=np.float32).sum(0)
        wins = [m[i:i + n] for i in range(0, len(m) - n + 1, h)]
        if not wins:
            continue
        E = _embed(model, wins)
        X.append(E)
        Y += [LEVEL_ROLE[role]] * len(E)
        G += [sid] * len(E)
    del model
    release()
    torch.save({"x": torch.cat(X), "level": torch.tensor(Y), "group": G}, GAME.replace("state_game", "state_roles"))
    return {"sections": len(set(G)), "windows": len(Y), "per level": dict(Counter(Y))}


def train_level(folds: int = 5) -> dict:
    """One intensity teacher from both sources: the game's own score (calm/horde/boss) and your Song Map roles.
    Ordinal: predicts a level 0..4. CV grouped by game segment / song section."""
    import torch
    Dg = torch.load(GAME, weights_only=False)
    Dr = torch.load(GAME.replace("state_game", "state_roles"), weights_only=False)
    xg = Dg["x"]
    yg = torch.tensor([LEVEL_GAME[STATES[i]] for i in Dg["y"].tolist()])
    x = torch.cat([xg, Dr["x"]]).cuda()
    y = torch.cat([yg, Dr["level"]]).cuda()
    src = torch.cat([torch.zeros(len(yg)), torch.ones(len(Dr["level"]))]).cuda()
    groups = [f"g{s}" for s in Dg["seg"].tolist()] + [f"r{s}" for s in Dr["group"]]
    ug = sorted(set(groups))
    random.Random(2).shuffle(ug)
    fold = {gg: i % folds for i, gg in enumerate(ug)}
    f = torch.tensor([fold[gg] for gg in groups], device="cuda")
    C = len(LEVELS)
    pred = torch.zeros(len(y), C, device="cuda")
    for k in range(folds):
        tr, te = f != k, f == k
        m = _fit(x[tr], y[tr], seed=k, C=C)
        with torch.no_grad():
            pred[te] = torch.softmax(m(x[te]), 1)
    lvl = (pred * torch.arange(C, device="cuda")).sum(1)
    rep = {"windows": len(y), "groups": len(ug)}
    for name, sel in (("all", torch.ones_like(src, dtype=torch.bool)), ("game score", src == 0), ("your Song Map", src == 1)):
        yy, ll = y[sel].float().cpu().numpy(), lvl[sel].cpu().numpy()
        rep[name] = {"level correlation (unseen)": round(float(np.corrcoef(ll, yy)[0, 1]), 3),
                     "within 1 level": round(float((np.abs(ll - yy) <= 1).mean()), 3),
                     "exact level": round(float((pred[sel].argmax(1) == y[sel]).float().mean()), 3)}
    final = _fit(x, y, seed=99, C=C)
    torch.save({"state": final.state_dict(), "F": x.shape[1], "levels": LEVELS, "C": C}, MODEL)
    json.dump(rep, open(os.path.join(HERE, "cache", "nn", "state_teacher_check.json"), "w"), indent=1)
    return rep


def _clf(F, C=len(STATES)):
    import torch.nn as nn
    return nn.Sequential(nn.LayerNorm(F), nn.Dropout(0.3), nn.Linear(F, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, C))


def _fit(x, y, steps=1500, seed=0, C=len(STATES)):
    import torch
    torch.manual_seed(seed)
    m = _clf(x.shape[1], C).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.05)
    w = 1.0 / torch.bincount(y, minlength=C).clamp_min(1).float()
    for _ in range(steps):
        b = torch.randint(len(x), (512,), device="cuda")
        loss = torch.nn.functional.cross_entropy(m(x[b]), y[b], weight=w / w.mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return m.eval()


def train(folds: int = 5) -> dict:
    """CV grouped by game segment (a segment's windows never in both train and test), then a final model."""
    import torch
    D = torch.load(GAME, weights_only=False)
    x, y, g = D["x"].cuda(), D["y"].cuda(), D["seg"]
    segs = sorted(set(g.tolist()))
    random.Random(1).shuffle(segs)
    fold = {s: i % folds for i, s in enumerate(segs)}
    f = torch.tensor([fold[s] for s in g.tolist()], device="cuda")
    pred = torch.zeros(len(y), len(STATES), device="cuda")
    for k in range(folds):
        tr, te = f != k, f == k
        m = _fit(x[tr], y[tr], seed=k)
        with torch.no_grad():
            pred[te] = torch.softmax(m(x[te]), 1)
    acc = (pred.argmax(1) == y).float().mean().item()
    # intensity order: calm < horde < boss - expected level vs truth
    lvl = (pred * torch.arange(len(STATES), device="cuda")).sum(1)
    rho = float(np.corrcoef(lvl.cpu().numpy(), y.cpu().numpy())[0, 1])
    per = {s: round(float(((pred.argmax(1) == y) & (y == i)).sum() / max(1, (y == i).sum())), 3) for i, s in enumerate(STATES)}
    final = _fit(x, y, seed=99)
    torch.save({"state": final.state_dict(), "F": x.shape[1], "states": STATES}, MODEL)
    rep = {"windows": len(y), "segments": len(segs), "accuracy (unseen segments)": round(acc, 3),
           "chance (largest class)": round(float(torch.bincount(y).max() / len(y)), 3),
           "intensity order correlation": round(rho, 3), "per state": per}
    json.dump(rep, open(os.path.join(HERE, "cache", "nn", "state_teacher_check.json"), "w"), indent=1)
    return rep


def load_teacher():
    import torch
    ck = torch.load(MODEL, weights_only=False)
    m = _clf(ck["F"], ck.get("C", len(STATES))).cuda()
    m.load_state_dict(ck["state"])
    return m.eval()


def songs(batch: int = 16) -> dict:
    """Every library song (cache/nn/wav24 mix) -> P(state) per 3 s window."""
    import torch
    from .mert import load
    from .wave import WAV_DIR
    from .gpu import release
    model, clf = load(), load_teacher()
    out = {}
    keys = sorted(p[:-4] for p in os.listdir(WAV_DIR) if p.endswith(".npy") and not p.endswith(".tmp.npy"))
    t0 = time.time()
    n, h = int(WIN * SR), int(HOP_S * SR)
    for i, k in enumerate(keys):
        y = np.load(os.path.join(WAV_DIR, k + ".npy")).astype(np.float32).sum(0)        # drums + bass + top = mix
        wins = [y[j:j + n] for j in range(0, max(1, len(y) - n + 1), h)]
        wins = [np.pad(w, (0, n - len(w))) for w in wins]
        E = _embed(model, wins, batch)
        with torch.no_grad():
            P = torch.softmax(clf(E.cuda()), 1).cpu().half()
        out[k] = {"p": P, "emb": E.half()}
        if i % 25 == 0:
            el = time.time() - t0
            print(f"{i}/{len(keys)} songs, {el:.0f}s, ~{el / max(1, i) * (len(keys) - i) / 60:.0f} min left", flush=True)
    del model
    release()
    torch.save({"songs": out, "hop_s": HOP_S, "win_s": WIN, "states": STATES}, SONGS)
    return {"songs": len(out), "seconds": round(time.time() - t0)}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    from .gpu import job
    with job(f"state_teacher {cmd}", need_mb=6000):
        print(json.dumps({"build": build, "train": train, "roles": build_roles, "level": train_level, "songs": songs}[cmd](), indent=1))
