"""SeamNet v3 - one head per KIND of change, so the examples stop confusing each other (2026-12-16).

v2 put every rated clip into one "is this seamless" score. But a song change, a jump inside a song and a stem remix are
judged differently, and each has its own natural examples:

  song change   a != b. Rated: quad / A/B / Moments options that go to another song.
                Natural: real bar lines.  Synthetic: cut / off-grid / crossfade / stem swap into another song (v1).
  in-song       a == b, a jump to another part of the same song. Rated: the same-song options.
                Natural: the song's OWN section changes (verse -> chorus, build -> drop, breakdown).
                Synthetic: a cut to a far bar of the same song, on and off the beat.
  remix         same song, same place, stems taken out and brought back. Rated: Moments options whose route kind is
                stems* / microlull_strip / dj.
                Natural: places where the song ITSELF drops a stem on a bar line for 1-8 bars and brings it back.
                Synthetic: stem mutes that start off the bar, end mid-phrase, or leave a hole (the song already had
                another stem out there).

The net is seam.build() started from models/seamnet_ft.pt plus three heads on the same trunk (each starts as a copy of
the old head). The old head keeps training on everything, so `net(x)` still answers as before; `net(x, cat)` answers
with the head for that kind of change. The checkpoint's "state" still loads into seam.build().

Split: the v2 split by rating record (70 / 10 / 20); the test 20% is only read for the final report, base vs v3.
Everything is batched on the GPU: the rated windows, the song bank and all sampling live there.

  python -m conductor.nn.seam_v3 cats           how the rated clips fall into the three kinds (CPU, no model)
  python -m conductor.nn.seam_v3 train [steps] [ft|v1]  -> models/seamnet_v3.pt + cache/nn/seam_v3.json
                                                (ft: start from seamnet_ft, the default; v1: from seamnet.pt)
  python -m conductor.nn.seam_v3 report         the test report again from the saved model
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import sys
import time

import numpy as np

from .seam import HERE, OUT, MODEL, SR, HOP, W, J, N_MELS, TYPES, MEL_DIR, Bank, _split, build
from .seam_ft import K, LAB, MODEL_FT, VAL, _clip_path, _prep

MODEL_V3 = os.path.join(HERE, "models", "seamnet_v3.pt")
REPORT = os.path.join(OUT, "seam_v3.json")
CATS = ("song change", "in-song", "remix")
NONE = -1                                   # no change of these kinds (keep / rest / silent / fade in): old head only
REMIX_KINDS = ("microlull_strip", "dj")     # + every kind that starts with "stems"
INSONG_KINDS = ("cutmix", "live")           # cuts between the song's own parts, written without steps
KINDS = TYPES + ("mute off the bar", "mute ends mid-phrase", "mute leaves a hole")
DROP_DB, BACK_DB, MAX_BARS = -12.0, -6.0, 8  # a stem this far under its usual level is out; above BACK_DB it is in
EVERY = 250                                 # steps between looks at the val split
N_CLIPS = ((0, 12), (1, 8), (2, 4), (NONE, 2))   # rated clips per step and kind: about in proportion, none drowned
N_PAIRS, N_MOM, N_GAME, N_LAD, N_MADE = 12, 4, 32, 6, 40


def _cast(dev):
    import torch
    return torch.autocast("cuda" if str(dev).startswith("cuda") else "cpu", dtype=torch.bfloat16,
                          enabled=str(dev).startswith("cuda"))


# ── which kind of change is a rated clip? ────────────────────────────────────
def route_cat(r) -> int:
    """A route / option dict (a, steps or b, kind) -> index into CATS, or NONE."""
    if not isinstance(r, dict):
        return NONE
    kind = str(r.get("kind") or "")
    if kind.startswith("stems") or kind in REMIX_KINDS:
        return 2
    bs = [s.get("b") for s in (r.get("steps") or []) if isinstance(s, dict) and s.get("b")]
    bs += [x for x in (r.get("b"), (r.get("follow") or {}).get("b")) if x]
    if bs:
        return 0 if any(b != r.get("a") for b in bs) else 1
    return 1 if kind in INSONG_KINDS else NONE


def _base(p) -> str:
    return re.split(r"[\\/]", str(p))[-1]


def categorise() -> dict:
    """{"clips": {clip file name: category}, "counts": {source: {category: {rating: n}}}} from the ratings file."""
    ans = json.load(open(os.path.join(HERE, "review", "ab", "answers.json"), encoding="utf-8"))
    clips, counts = {}, {}

    def put(src, clip, cat, y):
        if not clip:
            return
        clips.setdefault(_base(clip), cat)
        name = CATS[cat] if cat >= 0 else "other"
        lab = {1.0: "good", 0.6: "close", 0.0: "bad"}.get(y, "unrated")
        c = counts.setdefault(src, {}).setdefault(name, {})
        c[lab] = c.get(lab, 0) + 1

    for a in ans:
        if a.get("kind") == "quad":
            q = a["quad"]
            ys = {int(k): VAL[x] for k, x in (a.get("verdict") or {}).items() if x in VAL}
            if not ys:
                ys.update({a[k]: v for k, v in (("best", 1.0), ("worst", 0.0)) if isinstance(a.get(k), int)})
            for k, c in enumerate(q.get("clips") or []):
                o = (q.get("options") or [])
                put("quad", c, route_cat(o[k]) if k < len(o) else NONE, ys.get(k))
        elif "pair" in a:
            p, ch = a["pair"], a.get("choice")
            ok = ch in ("a", "b", "both_good", "both_bad")
            put("pair", p.get("clip_a"), route_cat(p.get("a")), (1.0 if ch in ("a", "both_good") else 0.0) if ok else None)
            put("pair", p.get("clip_b"), route_cat(p.get("b")), (1.0 if ch in ("b", "both_good") else 0.0) if ok else None)
        elif a.get("kind") == "moment":
            v = a.get("verdict") or {}
            for k, c in enumerate(a["moment"].get("clips") or []):
                cat, p = NONE, _clip_path(c)
                if p and os.path.exists(os.path.splitext(p)[0] + ".json"):
                    try:
                        cat = route_cat(json.load(open(os.path.splitext(p)[0] + ".json", encoding="utf-8")).get("route"))
                    except (OSError, ValueError):
                        pass
                put("moment", c, cat, VAL.get(v.get(str(k))))
    return {"clips": clips, "counts": counts}


def cats_report(stored: bool = True) -> dict:
    """Counts per kind and rating: in the ratings file, and (stored) in the windows v2 saved, per split."""
    cz = categorise()
    out = {"ratings file": cz["counts"]}
    if stored and os.path.exists(LAB):
        import torch
        D = torch.load(LAB, weights_only=False)
        st, miss = {}, 0
        for c in D["clips"]:
            b = _base(c["path"])
            miss += b not in cz["clips"]
            cat = cz["clips"].get(b, NONE)
            name = CATS[cat] if cat >= 0 else "other"
            lab = {1.0: "good", 0.6: "close", 0.0: "bad"}.get(c["y"], "unrated")
            d = st.setdefault(name, {}).setdefault(c["part"], {})
            d[lab] = d.get(lab, 0) + 1
        out["stored windows (labeled.pt)"] = st
        out["stored clips not found in the ratings file"] = miss
    return out


# ── model ────────────────────────────────────────────────────────────────────
def build_v3():
    import torch
    import torch.nn as nn

    class SeamV3(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = build()
            self.heads = nn.Linear(self.base.head.in_features, len(CATS))

        def copy_head(self):
            """Every kind starts where the old head is."""
            with torch.no_grad():
                self.heads.weight.copy_(self.base.head.weight.expand(len(CATS), -1))
                self.heads.bias.copy_(self.base.head.bias.expand(len(CATS)))

        def _z(self, x):
            b = self.base                                                     # the trunk of seam.build()'s forward
            h = b.tf(b.cnn(b.stem(x)).mean(2).transpose(1, 2) + b.pos)
            return (torch.softmax(b.att(h), 1) * h).sum(1)

        def both(self, x):
            """old head (n,), the three kinds (n, 3)."""
            z = self._z(x)
            return self.base.head(z).squeeze(-1), self.heads(z)

        @staticmethod
        def pick(old, c3, cat):
            """The logit of each row's own kind; cat (n,) long, NONE = the old head."""
            return torch.where(cat >= 0, c3.gather(1, cat.clamp(min=0)[:, None]).squeeze(1), old)

        def forward(self, x, cat=None):
            if cat is None:
                return self.base(x)                                           # as seam.build(): (logit, join type)
            z = self._z(x)
            old, c3 = self.base.head(z).squeeze(-1), self.heads(z)
            if not torch.is_tensor(cat):
                cat = torch.full((len(x),), int(cat), device=x.device)
            return self.pick(old, c3, cat.long()), self.base.aux(z)

    return SeamV3()


def _from_ft(device="cuda", path=MODEL_FT):
    """v3 at its start: the v2 net with its head copied into the three kinds (so it scores exactly as v2)."""
    import torch
    net = build_v3().to(device)
    ck = torch.load(path, map_location=device, weights_only=False)
    net.base.load_state_dict(ck["state"] if "state" in ck else ck)
    net.copy_head()
    return net


def load(device="cuda"):
    import torch
    net = build_v3().to(device)
    ck = torch.load(MODEL_V3, map_location=device, weights_only=False)
    net.base.load_state_dict(ck["state"])
    net.heads.load_state_dict(ck["heads"])
    return net.eval()


def cat_id(c) -> int:
    return c if isinstance(c, int) else CATS.index(c) if c in CATS else NONE


def scores(net, P, ct, cat, n: int = 96):
    """As conductor_net.seam_scores, with the head for the kind of change. P (B,F,80) power, ct (B) seconds of each
    change point, cat: one kind for all (index / name in CATS / NONE) or one per row (list or tensor)."""
    import torch
    B = len(ct)
    if torch.is_tensor(cat):
        c = cat.to(P.device).long().reshape(-1).expand(B)
    elif isinstance(cat, (list, tuple)):
        c = torch.tensor([cat_id(v) for v in cat], device=P.device)
    else:
        c = torch.full((B,), cat_id(cat), device=P.device)
    if B > n:
        return torch.cat([scores(net, P[k:k + n], ct[k:k + n], c[k:k + n], n) for k in range(0, B, n)])
    F = P.shape[1]
    fr = torch.round(torch.as_tensor(ct, device=P.device, dtype=torch.float32) * (SR / HOP)).long()
    idx = (fr[:, None] - J + torch.arange(W, device=P.device)[None]).clamp(0, F - 1)
    x = P.gather(1, idx[..., None].expand(-1, -1, P.shape[2])).transpose(1, 2)
    x = torch.log(x + 1e-4)
    x = x - x.mean(dim=(1, 2), keepdim=True)
    with torch.no_grad(), torch.autocast(P.device.type, dtype=torch.bfloat16, enabled=P.device.type == "cuda"):
        out = net(x[:, None], c)[0]
    return out.float().reshape(B)


# ── the songs' own changes, and synthetic ones, per kind (all on the GPU) ────
def own_drops(Cs, downbeats):
    """Where a song takes a stem out itself. Cs (3, T+1): running sum of each stem's power; downbeats in frames.
    -> each stem's usual bar power (3,), the mix's usual bar power, [(stem, first frame out, frame it is back)]:
    a stem at its usual level, then DROP_DB under it from a bar line for 1-MAX_BARS bars, then back on a bar line."""
    T = Cs.shape[1] - 1
    d = np.unique(np.clip(np.asarray(downbeats, np.int64), 0, T))
    if len(d) < 4:
        return np.ones(3), 1.0, []
    be = np.diff(Cs[:, d], axis=1) / np.diff(d)                              # (3, bars)
    use = np.percentile(be, 70, axis=1) + 1e-9                               # as stem_room: a stem's usual power
    mix = float(np.percentile(be.sum(0), 60)) + 1e-9
    mid = (d[:-1] + d[1:]) // 2
    h1 = (Cs[:, mid] - Cs[:, d[:-1]]) / np.maximum(mid - d[:-1], 1)          # the first half of each bar
    ev = []
    for s in range(3):
        if use[s] <= 0.02 * mix:                                             # the song hardly has this stem
            continue
        db = 10 * np.log10(be[s] / use[s] + 1e-9)
        dh = 10 * np.log10(h1[s] / use[s] + 1e-9)
        out, inn = db < DROP_DB, db > BACK_DB
        b, nb = 1, len(db)
        while b < nb:
            if out[b] and inn[b - 1]:
                e = b
                while e < nb and out[e]:
                    e += 1
                # out from the bar line itself (not fading through the bar), and back on one
                if e < nb and inn[e] and e - b <= MAX_BARS and dh[b] < DROP_DB + 3 and dh[e] > BACK_DB - 3:
                    ev.append((s, int(d[b]), int(d[e])))
                b = e
            else:
                b += 1
    return use, mix, ev


class CatBank(Bank):
    """seam.Bank with every draw made on the GPU, and batches per kind of change."""

    def __init__(self, keys, device="cuda", seed=None):
        import torch
        super().__init__(keys, device)
        dev = device
        self.g = torch.Generator(device=dev)
        if seed is not None:
            self.g.manual_seed(seed)
        tot, step = self.M.shape[-1], 1 << 18
        C = torch.zeros(3, tot + 1, dtype=torch.float64, device=dev)
        for s in range(0, tot, step):
            C[:, s + 1:s + 1 + step] = self.M[:, :, s:s + step].float().square().sum(1)
        self.C = C.cumsum_(1)                                                 # stem power up to each frame
        Cn = self.C.cpu().numpy()
        use, mix, edges, db, sec = [], [], [], [], []
        self.n_drops = 0
        for i, s in enumerate(self.songs):
            meta = json.load(open(os.path.join(MEL_DIR, s["key"] + ".json"), encoding="utf-8"))
            u, m, ev = own_drops(Cn[:, s["off"]:s["off"] + s["T"] + 1], meta["downbeats"])
            use.append(u)
            mix.append(m)
            self.n_drops += len(ev)
            hi = s["T"] - (W - J) - 8
            edges += [(i, st, f0, f1, c) for st, f0, f1 in ev for c in (f0, f1) if J + 32 <= c <= hi]
            db.append(s["db"])
            sec.append(s["secs"])
        del Cn
        T_ = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)
        L_ = lambda a: T_(a, torch.long)
        self.S = len(self.songs)
        self.s_off, self.s_T = L_([s["off"] for s in self.songs]), L_([s["T"] for s in self.songs])
        self.s_beat, self.s_tempo = T_([s["beat"] for s in self.songs]), T_([s["tempo"] for s in self.songs])
        self.s_use, self.s_mix = T_(np.stack(use)), T_(mix)
        self.s_bar = T_([float(np.median(np.diff(s["db"]))) for s in self.songs])   # frames per bar, from its own grid
        self.db, self.dbn = L_(np.concatenate(db)), L_([len(x) for x in db])
        self.db0 = self.dbn.cumsum(0) - self.dbn
        self.sec, self.secn = L_(np.concatenate(sec) if any(sec) else []), L_([len(x) for x in sec])
        self.sec0 = self.secn.cumsum(0) - self.secn
        self.edges = L_(edges).reshape(-1, 5)                                 # song, stem, out, back, the edge to show
        self.f = torch.arange(W, device=dev, dtype=torch.float32)
        self.mult = T_([1.0, 2.0, 0.5])

    # draws
    def _r(self, *shape):
        import torch
        return torch.rand(*shape, device=self.dev, generator=self.g)

    def _ri(self, hi, *shape):
        """whole numbers in [0, hi); hi a number or a tensor of the same shape."""
        import torch
        v = (self._r(*shape) * hi).long()
        return torch.minimum(v, torch.as_tensor(hi, device=self.dev).long() - 1).clamp(min=0)

    def _choice(self, vals, n):
        import torch
        return torch.tensor(vals, device=self.dev, dtype=torch.float32)[self._ri(len(vals), n)]

    def _db(self, a):
        return self.db[self.db0[a] + self._ri(self.dbn[a], *a.shape)]

    def _ja(self, a, p_sec):
        """A bar line of song a; with chance p_sec one of its section boundaries."""
        import torch
        ja = self._db(a)
        if len(self.sec):
            k = (self.sec0[a] + self._ri(self.secn[a].clamp(min=1), *a.shape)).clamp(max=len(self.sec) - 1)
            ja = torch.where((self.secn[a] > 0) & (self._r(*a.shape) < p_sec), self.sec[k], ja)
        return ja

    def _partner(self, a, tries: int = 32):
        """Another song whose tempo (or double / half) is within 12%, and the rate that matches it to a."""
        import torch
        n = len(a)
        cand = (a[:, None] + 1 + self._ri(max(self.S - 1, 1), n, tries)) % self.S
        r = (self.s_tempo[a][:, None, None] / (self.s_tempo[cand][:, :, None] * self.mult)).reshape(n, -1)
        ok = (r >= 0.88) & (r <= 1.12)
        k = ok.float().argmax(1, keepdim=True)
        return cand.gather(1, k // 3).squeeze(1), torch.where(ok.any(1), r.gather(1, k).squeeze(1), torch.ones_like(r[:, 0]))

    def _mix(self, idxA, wA, idxB=None, wB=None):
        import torch
        x = self._gather(idxA, wA)
        if idxB is not None:
            x = x + self._gather(idxB, wB)
        x = torch.log(x * (10 ** (self._r(len(x)) * 1.2 - 0.6))[:, None, None] + 1e-4)
        return (x - x.mean(dim=(1, 2), keepdim=True))[:, None]

    def _j(self, n):
        return (J - 24 + self._ri(49, n)).float()                             # the join is near the centre, not on it

    # batches
    def joins(self, n, cat):
        """Song change (cat 0): real bar lines vs cut / off-grid / crossfade / stem swap into another song (v1).
        In-song (cat 1): the song's own section changes vs a cut to a far bar of the same song, on or off the beat."""
        import torch
        a, pos, j = self._ri(self.S, n), self._r(n) < 0.5, self._j(n)
        one = torch.ones(n, device=self.dev)
        if cat == 0:
            ja = self._ja(a, 0.3)
            t = self._choice((1, 1, 3, 4, 4, 5, 5), n).long()
            b, rate = self._partner(a)
            jb = self._db(b)
        else:
            ja = self._ja(a, torch.where(pos, 0.75 * one, 0.5 * one))
            t = self._choice((2, 2, 2, 3, 3), n).long()
            b, rate = a, one
            cand = self.db[self.db0[a][:, None] + self._ri(self.dbn[a][:, None].expand(n, 8), n, 8)]
            far = (cand - ja[:, None]).abs() > 32 * self.s_beat[a][:, None]
            jb = cand.gather(1, far.float().argmax(1, keepdim=True)).squeeze(1)
        kind = torch.where(pos, torch.zeros_like(t), t)
        shift = torch.where(kind == 3, self._choice((0.25, 0.5, 0.75, 1.5, 2.5), n) * self.s_beat[b], 0 * one)
        rel = self.f[None] - j[:, None]                                       # (n, W) frames from the join
        idxA = (self.s_off[a] + ja)[:, None] + rel
        pb = (jb + shift)[:, None] + rel * rate[:, None]
        idxB = self.s_off[b][:, None] + torch.minimum(pb.clamp(min=0), (self.s_T[b] - 2)[:, None].float())
        post = (rel >= 0).float()[:, None]                                    # (n, 1, W)
        Lx = (self._choice((1, 2, 4), n) * 4 * self.s_beat[a]).clamp(max=W - 16)
        start = j - Lx * torch.where(self._r(n) < 0.5, one, 0.5 * one)
        xb = torch.sin(((self.f[None] - start[:, None]) / Lx[:, None]).clamp(0, 1) * (math.pi / 2)).square()[:, None]
        sw = self._r(n, 3) < 0.5                                              # stem swap: 1 or 2 stems switch to B
        sw = torch.where(sw.any(1, keepdim=True), sw, torch.nn.functional.one_hot(self._ri(3, n), 3).bool())
        sw[:, 2] = sw[:, 2] & ~sw.all(1)
        k = kind[:, None, None]
        full = post.expand(n, 3, W)
        wB = torch.where(k == 4, xb.expand(n, 3, W), torch.where(k == 5, post * sw[:, :, None].float(),
                                                                torch.where(k == 0, torch.zeros_like(full), full)))
        return self._mix(idxA, 1.0 - wB, idxB, wB), pos.float(), kind

    def remix(self, n):
        """Remix (cat 2): the song's own stem drop or its return on a bar line, vs a made mute of a stem that is
        playing: started off the bar, ended mid-phrase, or (at an own drop) the other two taken out too = a hole."""
        import torch
        pos, j = self._r(n) < 0.5, self._j(n)
        m = 6 * n                                                             # draw spare, keep the usable ones
        a, st = self._ri(self.S, m), self._ri(3, m)
        ja, bar = self._db(a).float(), self.s_bar[a]
        offbar = self._r(m) < 0.5                                             # else: on the bar, ends inside one
        start = ja + torch.where(offbar, self._choice((1, 2, 3, 4, 5, 6, 7), m) / 8 * bar, torch.zeros_like(bar))
        length = torch.where(offbar, self._choice((1, 2, 4, 8), m),
                             self._choice((0, 1, 2), m) + self._choice((3, 6, 10, 13), m) / 16) * bar
        end = start + length
        centre = torch.where(self._r(m) < 0.5, end, start)
        e0 = start.long().clamp(min=0)
        e1 = torch.minimum(end.long(), self.s_T[a]).clamp(min=1)
        en = ((self.C[st, self.s_off[a] + e1] - self.C[st, self.s_off[a] + e0]) / (e1 - e0).clamp(min=1)).float()
        u = self.s_use[a, st]
        ok = (centre >= J + 32) & (centre <= self.s_T[a] - (W - J) - 8) & (e1 > e0) \
            & (en >= 0.25 * u) & (u > 0.02 * self.s_mix[a])                   # the stem is really playing there
        p = ok.nonzero().squeeze(1)
        p = p if len(p) else torch.arange(m, device=self.dev)
        p = p[torch.arange(n, device=self.dev) % len(p)]
        a, start, end, centre = a[p], start[p], end[p], centre[p]
        mute = torch.nn.functional.one_hot(st[p], 3).bool()
        kind = torch.where(offbar[p], 6, 7)
        if len(self.edges):
            e = self.edges[self._ri(len(self.edges), n)]
            hole = ~pos & (self._r(n) < 0.2)
            own = pos | hole
            a = torch.where(own, e[:, 0], a)
            start, end = torch.where(own, e[:, 2].float(), start), torch.where(own, e[:, 3].float(), end)
            centre = torch.where(own, e[:, 4].float(), centre)
            mute = torch.where(hole[:, None], ~torch.nn.functional.one_hot(e[:, 1], 3).bool(), mute) & ~pos[:, None]
            kind = torch.where(pos, 0, torch.where(hole, 8, kind))
        else:                                                                 # no own drops in this bank: plain bars
            a2 = self._ri(self.S, n)
            a, centre = torch.where(pos, a2, a), torch.where(pos, self._db(a2).float(), centre)
            mute, kind = mute & ~pos[:, None], torch.where(pos, 0, kind)
        pf = centre[:, None] + self.f[None] - j[:, None]                      # song frame of each window frame
        ramp = 1 + 3 * self._r(n)[:, None]
        inside = ((pf - start[:, None]) / ramp).clamp(0, 1) * ((end[:, None] - pf) / ramp).clamp(0, 1)
        left = 0.03 * self._r(n)                                              # what stays of a muted stem (power)
        wA = 1.0 - mute[:, :, None].float() * inside[:, None] * (1 - left)[:, None, None]
        return self._mix(self.s_off[a][:, None] + pf, wA), pos.float(), kind

    def batch(self, n, cat):                                                  # noqa: the per-kind batch (GPU draws)
        """x (n,1,80,W) normalised log-mel, y 1 natural / 0 made, kind: index into KINDS."""
        return self.remix(n) if cat == 2 else self.joins(n, cat)


# ── the rated windows, on the GPU ────────────────────────────────────────────
class Labeled:
    """labeled.pt (seam_ft build) on the device, each clip with its kind of change."""

    def __init__(self, device="cuda"):
        import torch
        D = torch.load(LAB, weights_only=False)
        cl, cmap = D["clips"], categorise()["clips"]
        N = len(cl)
        self.N, self.dev = N, device
        self.X = torch.empty(N, K, N_MELS, W, dtype=torch.half, device=device)
        for s in range(0, N, 256):
            self.X[s:s + 256] = torch.stack([c["x"] for c in cl[s:s + 256]]).to(device)
        self.M = torch.stack([c["mask"] for c in cl]).to(device)
        self.y = torch.tensor([float("nan") if c["y"] is None else c["y"] for c in cl], device=device)
        self.cat = torch.tensor([cmap.get(_base(c["path"]), NONE) for c in cl], device=device)
        self.part = [c["part"] for c in cl]
        self.tags = [set(c["tags"]) for c in cl]
        pairs = [(a, b, p, 0) for a, b, p in D["pairs"]]
        groups = {}                                                           # Moments: Good over Bad, same kind
        for i, c in enumerate(cl):
            if c["src"] == "moment" and c["y"] in (0.0, 1.0) and int(self.cat[i]) >= 0:
                groups.setdefault((re.sub(r"_\d+\.\w+$", "", _base(c["path"])), int(self.cat[i]), c["part"]), []).append(i)
        for (_, _, p), ids in groups.items():
            pairs += [(g, b, p, 1) for g in ids if cl[g]["y"] == 1.0 for b in ids if cl[b]["y"] == 0.0]
        self.pa = torch.tensor([p[0] for p in pairs], device=device)
        self.pb = torch.tensor([p[1] for p in pairs], device=device)
        self.ppart = [p[2] for p in pairs]
        self.pmom = torch.tensor([p[3] for p in pairs], device=device).bool()
        self.game_x, self.game_y = D["game_x"].to(device), D["game_y"].float().to(device)
        self.game_part, self.ladder, self.ladder_part = D["game_part"], D["ladder"].to(device), D["ladder_part"]

    def idx(self, parts, part):
        import torch
        return torch.tensor([i for i, p in enumerate(parts) if p == part], device=self.dev, dtype=torch.long)


def _softmin(lo, M):
    """(B,K) window logits, (B,K) mask -> the clip's soft-minimum (its worst seam counts)."""
    import torch
    return -torch.logsumexp(torch.where(M, -lo, torch.full_like(lo, -1e4)), dim=1)


def _auc(pos, neg):
    """Share of (pos, neg) pairs where pos scores higher (ties half)."""
    if not len(pos) or not len(neg):
        return None
    d = pos[:, None].double() - neg[None, :].double()
    return round(float((d > 0).double().mean() + 0.5 * (d == 0).double().mean()), 3)


def _clip_scores(net, L, ids, own: bool = True, n: int = 64):
    """Each clip's score from its own kind's head (own) or the old head. -> (len(ids),)"""
    import torch
    out = []
    with torch.no_grad(), _cast(L.dev):
        for s in range(0, len(ids), n):
            b = ids[s:s + n]
            x = _prep(L.X[b].reshape(len(b) * K, N_MELS, W))[:, None]
            lo = net(x, L.cat[b].repeat_interleave(K) if own else None)[0]
            out.append(_softmin(lo.float().reshape(len(b), K), L.M[b]))
    return torch.cat(out) if out else torch.zeros(0, device=L.dev)


def _rated(net, L, part, own: bool = True) -> dict:
    """Per kind of change, on one split: Good vs Bad AUC, the preferred option scored higher, n."""
    import torch
    net.eval()
    ids = L.idx(L.part, part)
    s = torch.full((L.N,), float("nan"), device=L.dev)
    s[ids] = _clip_scores(net, L, ids, own)
    inpart = torch.zeros(L.N, dtype=torch.bool, device=L.dev)
    inpart[ids] = True
    pin = torch.tensor([p == part for p in L.ppart], device=L.dev)
    out = {}
    for name, sel in [("all", torch.ones_like(inpart))] + [(c, L.cat == k) for k, c in enumerate(CATS)] + \
                     [("other", L.cat == NONE)]:
        m = inpart & sel
        g, b = s[m & (L.y == 1.0)], s[m & (L.y == 0.0)]
        r = {"n": int(m.sum()), "Good vs Bad AUC": _auc(g, b), "Good vs Bad n": f"{len(g)} vs {len(b)}"}
        both = sel[L.pa] & sel[L.pb] & pin
        for key, pm in (("preferred option scored higher", both & ~L.pmom), ("Good over Bad in one moment", both & L.pmom)):
            r[key] = round(float((s[L.pa[pm]] > s[L.pb[pm]]).float().mean()), 3) if bool(pm.any()) else None
            r[key + " n"] = int(pm.sum())
        out[name] = r
    out["all"]["pairs across two kinds n"] = int((pin & ~L.pmom & (L.cat[L.pa] != L.cat[L.pb])).sum())
    net.train()
    return out


def _pick(r) -> float:
    """Checkpoint choice on the val split: your verdicts and choices overall, and each kind that has enough."""
    v = [r["all"]["Good vs Bad AUC"], r["all"]["preferred option scored higher"]]
    for c in CATS:
        g, b = (int(x) for x in r[c]["Good vs Bad n"].split(" vs "))
        if min(g, b) >= 5:
            v.append(r[c]["Good vs Bad AUC"])
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else 0.0


def _selfsup(net, sets, own: bool = True) -> dict:
    """Natural vs made, per kind, on songs never trained on: AUC overall and per type of made change."""
    import torch
    net.eval()
    out = {}
    with torch.no_grad(), _cast(next(net.parameters()).device):
        for cat, bs in sets.items():
            lo = torch.cat([net(x, cat if own else None)[0].float() for x, _, _ in bs])
            y, k = torch.cat([b[1] for b in bs]), torch.cat([b[2] for b in bs])
            out[CATS[cat]] = {"natural vs made AUC": _auc(lo[y > 0.5], lo[y < 0.5]),
                              "n": f"{int((y > 0.5).sum())} vs {int((y < 0.5).sum())}",
                              "per type": {KINDS[t]: _auc(lo[y > 0.5], lo[k == t]) for t in sorted(set(k.tolist())) if t}}
    net.train()
    return out


def _side(**runs) -> dict:
    """{model: {kind: metrics}} -> {kind: {model: metrics}}"""
    return {kind: {name: r[kind] for name, r in runs.items()} for kind in next(iter(runs.values()))}


def _banks():
    keys = [os.path.basename(p)[:-4] for p in glob.glob(os.path.join(MEL_DIR, "*.npy"))]
    tr, va = _split(keys)                                                     # the songs v1 / v2 trained on, and not
    return tr, va


def _heldout_sets(va, n: int = 128, k: int = 8, dev="cuda"):
    from .gpu import release
    vb = CatBank(va, dev, seed=7)
    sets = {c: [vb.batch(n, c) for _ in range(k)] for c in range(len(CATS))}
    info = {"songs": len(vb.songs), "own stem drops": vb.n_drops}
    del vb
    release()
    return sets, info


def train(steps: int = 4000, dev: str = "cuda", start: str = "ft") -> dict:
    """start "ft": from seamnet_ft (v2). start "v1": from seamnet.pt - v2 already fits its train ratings almost
    perfectly (Good vs Bad 0.999 there, 0.60 on test), so from v2 the rated clips have little left to teach."""
    import torch
    from ..train_libs import _game_running, _low_priority
    _low_priority()
    while _game_running():
        print("waiting for Darktide to close", flush=True)
        time.sleep(120)
    t0 = time.time()
    L = Labeled(dev)
    tr, va = _banks()
    sets, held = _heldout_sets(va, dev=dev)
    bank = CatBank(tr, dev)
    print(f"data on the GPU in {time.time() - t0:.0f}s: {L.N} rated clips, {len(L.pa)} pairs, {len(bank.songs)} songs "
          f"({bank.n_drops} own stem drops, {len(bank.sec)} section changes); held out {held}", flush=True)
    net = _from_ft(dev)                                                       # = v2 until the first step
    base = {p: _rated(net, L, p) for p in ("val", "test")}
    base_ss = _selfsup(net, sets)
    if start == "v1":
        net = _from_ft(dev, MODEL)
    print("base (seamnet_ft) val:", json.dumps(base["val"]), flush=True)
    opt = torch.optim.AdamW([{"params": net.base.parameters(), "lr": 5e-5},
                             {"params": net.heads.parameters(), "lr": 5e-4}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    g = torch.Generator(device=dev)
    g.manual_seed(11)
    take = lambda ids, k: ids[torch.randint(len(ids), (k,), device=dev, generator=g)]
    rated = ~torch.isnan(L.y)
    intr = torch.zeros(L.N, dtype=torch.bool, device=dev)
    intr[L.idx(L.part, "train")] = True
    per = [(c, (intr & rated & (L.cat == c)).nonzero().squeeze(1), k) for c, k in N_CLIPS]
    per = [(c, ids, k) for c, ids, k in per if len(ids)]
    ptr = torch.tensor([p == "train" for p in L.ppart], device=dev)
    tr_p, tr_m = (ptr & ~L.pmom).nonzero().squeeze(1), (ptr & L.pmom).nonzero().squeeze(1)
    tr_g, tr_l = L.idx(L.game_part, "train"), L.idx(L.ladder_part, "train")
    lo_i, hi_i = (list(v) for v in zip(*[(a, b) for a in range(6) for b in range(a + 1, 6)]))
    NS = N_MADE                                                               # made / natural windows per kind
    patience = int(os.environ.get("CONDUCTOR_PATIENCE", "4") or 0) * 500      # steps without a better val (0 = off)
    best, best_r, best_step, hist = -1.0, None, 0, []
    for step in range(1, steps + 1):
        cb = torch.cat([take(ids, k) for _, ids, k in per])
        pi = torch.cat([take(tr_p, N_PAIRS)] + ([take(tr_m, N_MOM)] if len(tr_m) else []))
        ids = torch.cat([cb, L.pa[pi], L.pb[pi]])
        gb, lb = take(tr_g, N_GAME), take(tr_l, N_LAD)
        syn = [bank.batch(NS, c) for c in range(len(CATS))]
        x = torch.cat([_prep(L.X[ids].reshape(-1, N_MELS, W))[:, None], _prep(L.game_x[gb])[:, None],
                       _prep(L.ladder[lb].reshape(-1, N_MELS, W))[:, None]] + [s[0] for s in syn])
        if float(torch.rand((), device=dev, generator=g)) < 0.5:              # as v1: hide a band of frequencies
            f0 = int(torch.randint(N_MELS - 12, (), device=dev, generator=g))
            x[:, :, f0:f0 + 4 + int(torch.randint(9, (), device=dev, generator=g))] = 0
        with _cast(dev):
            old, c3 = net.both(x)
        old, c3 = old.float(), c3.float()
        n0, nc, npair = len(ids) * K, len(cb), len(pi)
        own = net.pick(old[:n0], c3[:n0], L.cat[ids].repeat_interleave(K))
        s_own, s_old = _softmin(own.reshape(-1, K), L.M[ids]), _softmin(old[:n0].reshape(-1, K), L.M[ids])
        yc, one = L.y[cb], torch.ones(npair, device=dev)
        l_clip = bce(s_own[:nc], yc) + 0.5 * bce(s_old[:nc], yc)
        l_pair = bce(s_own[nc:nc + npair] - s_own[nc + npair:], one) + 0.5 * bce(s_old[nc:nc + npair] - s_old[nc + npair:], one)
        n1 = n0 + len(gb)
        l_game = bce(old[n0:n1], L.game_y[gb])                                # the game's own joins: the old head
        ls = old[n1:n1 + 6 * len(lb)].reshape(-1, 6)
        dl = ls[:, lo_i] - ls[:, hi_i]
        l_lad = bce(dl, torch.ones_like(dl))
        l_syn, n2 = torch.zeros((), device=dev), n1 + 6 * len(lb)
        for c, (_, y, _) in enumerate(syn):
            seg = slice(n2 + c * NS, n2 + (c + 1) * NS)
            l_syn = l_syn + bce(c3[seg, c], y) + (0.5 * bce(old[seg], y) if c < 2 else 0.0)   # stem mutes: not v1's
        loss = l_clip + l_pair + 0.5 * l_game + 0.5 * l_lad + 0.5 * l_syn
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % EVERY == 0 or step == steps:
            r = _rated(net, L, "val")
            sc = _pick(r)
            hist.append({"step": step, "pick": round(sc, 4), **{k: {m: v[m] for m in ("Good vs Bad AUC", "preferred option scored higher")}
                                                                for k, v in r.items()}})
            print(f"step {step} loss {loss.item():.3f} clip {l_clip.item():.3f} pair {l_pair.item():.3f} "
                  f"made {l_syn.item():.3f} val {sc:.3f} {hist[-1]} {time.time() - t0:.0f}s", flush=True)
            if sc > best:
                best, best_r, best_step = sc, r, step
                torch.save({"state": net.base.state_dict(), "heads": net.heads.state_dict(), "cats": CATS,
                            "step": step, "val": r}, MODEL_V3)
            elif patience and step - best_step >= patience:
                print(f"no better val for {step - best_step} steps: stopping", flush=True)
                break
    del bank, opt
    from .gpu import release
    release()
    net = load(dev)
    rep = {"what": "per kind of change, on the test split neither model trained on: base = seamnet_ft, v3 = each "
                   "clip scored by its own kind's head, v3 old head = the head existing callers read",
           "test": _side(base=base["test"], v3=_rated(net, L, "test"), **{"v3 old head": _rated(net, L, "test", False)}),
           "val": _side(base=base["val"], v3=best_r),
           "natural vs made, held-out songs": _side(base=base_ss, v3=_selfsup(net, sets)),
           "held out": held, "rated clips by kind": cats_report(False)["ratings file"],
           "started from": start, "best_step": best_step, "steps": step, "history": hist}
    json.dump(rep, open(REPORT, "w", encoding="utf-8"), indent=1)
    return rep


def report() -> dict:
    """The test split again, base vs the saved v3."""
    L = Labeled("cuda")
    sets, held = _heldout_sets(_banks()[1])
    base, net = _from_ft("cuda"), load("cuda")
    rep = {"test": _side(base=_rated(base, L, "test"), v3=_rated(net, L, "test"),
                         **{"v3 old head": _rated(net, L, "test", False)}),
           "natural vs made, held-out songs": _side(base=_selfsup(base, sets), v3=_selfsup(net, sets)), "held out": held}
    old = json.load(open(REPORT, encoding="utf-8")) if os.path.exists(REPORT) else {}
    json.dump({**old, **rep}, open(REPORT, "w", encoding="utf-8"), indent=1)
    return rep


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "cats"
    if cmd == "cats":
        print(json.dumps(cats_report("quick" not in sys.argv), indent=1))
    elif cmd in ("train", "report"):
        from .gpu import job
        with job(f"seam_v3 {cmd}", need_mb=12000):
            if cmd == "train":
                rep = train(int(sys.argv[2]) if len(sys.argv) > 2 else 4000, start=sys.argv[3] if len(sys.argv) > 3 else "ft")
                print(json.dumps({k: v for k, v in rep.items() if k != "history"}, indent=1))
            else:
                print(json.dumps(report(), indent=1))
