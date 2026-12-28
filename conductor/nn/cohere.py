"""The join teacher, second generation: does it sound like ONE song going somewhere? (2026-12-23, training only, never shipped)

2026-12-23 user: "we have all of these songs ... seamlessly blended together as they transition to different states. We should use
that as this is what a good blend sounds like, and pair that against the ones that we've labeled as shit", so that it hears "it
sounds cohesive versus not". The jumps are fine; how they sound is not ("like a record skipping"; one bar, "and then blending that
bar again in the next bar").

SeamNet (seam.py, seam_ft.py) hears 6 s and passed 21 of 23 short jumps and all 13 inserts of the mission the user called bad.
This one hears 24 s (9.3 s before the join, 14.5 s after) and learns in pairs that share the same music before the join:

  whole     the song's OWN change of part (60 %), else a bar line of it
  jump      the same place, but the song jumps to a far bar: cut or 0.3 s, on the beat
  off       the same jump, 20-150 ms (or half a beat) off the beat
  insert    one or two bars of another part over the ducked song, then the song again where it was
  stutter   that bar, and 0-4 bars later the song jumps to the very same bar
  hop       a jump, and another one 1-8 s later
  hole      the level falls away for 0.4-2 s
  song      another song, tempo matched: crossfade of 1-8 bars or part by part. NOT called wrong: only its off-beat twin is worse
  rated     every blend, A/B choice and moment the user rated, on the whole 24 s

Scoring a render: score() below, same call as conductor_net.seam_scores. CONDUCTOR_COHERE=1 makes training use it (nothing live).

  python -m conductor.nn.cohere rated            windows of the rated clips -> cache/nn/cohere_rated.pt   (this PC has the clips)
  python -m conductor.nn.cohere exam             tonight's mission, joins the user named, as played / repaired -> cohere_exam.pt
  python -m conductor.nn.cohere mission [stamp..] missions rebuilt from their logs, the exam -> cache/nn/exam/<stamp>.pt
  python -m conductor.nn.cohere train [steps]    -> models/cohere.pt + cache/nn/cohere.json ("pass": may training use it?)
  python -m conductor.nn.cohere smoke            60 steps on a few songs: plumbing only
"""
from __future__ import annotations

import glob
import json
import math
import os
import random
import sys
import time

import numpy as np

from .seam import HERE, OUT, SR, HOP, N_MELS, MEL_DIR, _split

ON = os.environ.get("CONDUCTOR_COHERE", "0") == "1"
MODEL = os.path.join(HERE, "models", "cohere.pt")
# EAR (2026-12-24 user, after rating the exam by ear: 5 of 22 blends it called bad were fine, and real transitions start ~3 s before the
# map's line): good = the songs' own transitions, bad = broken joins and what the user rated bad; a blend of the game is not bad for being
# one; 36 s windows; the user's ratings choose the try and are the exam.
EAR = os.environ.get("CONDUCTOR_COHERE_EAR", "0") == "1"
RATED, EXAM = os.path.join(OUT, "cohere_rated_long.pt" if EAR else "cohere_rated.pt"), os.path.join(OUT, "cohere_exam.pt")
REPORT = os.path.join(OUT, "cohere.json")
# HEAR (2026-12-25): learns to hear like MERT (768 numbers a moment, squeezed to 192) and to find joins; no rating is learned from. The
# teachers before it had learned the ratings by heart: 0.95 on those, 0.6 on new ones.
HEAR = os.environ.get("CONDUCTOR_COHERE_HEAR", "0") == "1"
NH = 192
BYTES = EAR or HEAR                             # songs on the card at one byte a value: the whole library fits
W, J = 1536 if EAR else 1024, 400                               # frames at 43 a second: 23.8 s, the join 9.3 s in
FPS = SR / HOP
KINDS = ("whole", "jump", "off", "insert", "stutter", "hop", "hole", "song", "song off")
WRONG = (1, 2, 3, 4, 5, 6)                     # called "not whole"; "song" only takes part in pairs and ratings
EPS = 1e-4
REMIX = os.environ.get("CONDUCTOR_COHERE_REMIX", "0" if EAR or os.environ.get("CONDUCTOR_COHERE_STEADY") == "1" else "1") == "1"
EXAMS = os.path.join(OUT, "exam")              # one file per rebuilt mission
EXAMS_BAR = os.path.join(OUT, "exam_bar")      # the same missions, untouched places ON BAR LINES as every join is (2026-12-24: a teacher
                                               # had learned to see the bar line in the middle of the window: 0.94, and 0.75 without that)
JOINS = os.path.join(OUT, "joins_bar")          # the same for older missions: real joins to learn from, never the exam's
MISSIONS = ("2026-12-22_205143", "2026-12-22_213212", "2026-12-22_220223", "2026-12-23_115616", "2026-12-23_212922",
            "2026-12-23_220115", "2026-12-23_230450")


# ── the examples, made on the graphics card ───────────────────────────────────
class Bank:
    """Every song's drums / bass / rest spectrograms on the card. batch() -> pairs that share what came before the join."""

    def __init__(self, keys, device="cuda"):
        import torch
        self.dev, self.S, mats, off = device, [], [], 0
        for k in keys:
            try:
                me = json.load(open(os.path.join(MEL_DIR, k + ".json"), encoding="utf-8"))
                m = np.load(os.path.join(MEL_DIR, k + ".npy"))
            except (OSError, ValueError):
                continue
            T = m.shape[-1]
            db = np.array([f for f in me.get("downbeats") or [] if J + 16 <= f <= T - (W - J) - 16], np.float32)
            if len(db) < 12 or not me.get("tempo"):
                continue
            alld = np.array(me["downbeats"], np.float32)
            bar = float(np.median(np.diff(alld)))
            sec = np.array([f for f in me.get("sections") or [] if J + 16 <= f <= T - (W - J) - 16], np.float32)
            self.S.append({"key": k, "off": off, "T": T, "db": db, "sec": sec if len(sec) else db, "bar": bar, "tempo": float(me["tempo"])})
            if EAR:
                self.S[-1]["trans"] = own_changes(m, me)
            if BYTES:
                m = np.clip(np.round((np.log(m.astype(np.float32) ** 2 + EPS) + 9.3) * 10), 0, 255).astype(np.uint8)
            mats.append(m)
            off += T
        self.M = torch.from_numpy(np.concatenate(mats, -1)).to(device)
        t = lambda k, ty=torch.float32: torch.tensor([s[k] for s in self.S], device=device, dtype=ty)
        self.off, self.T, self.bar, self.tempo = t("off"), t("T"), t("bar"), t("tempo")

        def pad(k):
            n = max(len(s[k]) for s in self.S)
            a = torch.zeros(len(self.S), n, device=device)
            for i, s in enumerate(self.S):
                a[i, :len(s[k])] = torch.from_numpy(s[k]).to(device)
            return a, torch.tensor([len(s[k]) for s in self.S], device=device)
        (self.db, self.ndb), (self.sec, self.nsec) = pad("db"), pad("sec")
        if EAR:
            self.trans, self.ntrans = pad("trans")
        # how each bar sounds (its two bars, 3 parts x 80 bands): the live player lands on bars that sound alike
        self.look = torch.zeros(len(self.S), self.db.shape[1], 3 * N_MELS, device=device)
        for i, s in enumerate(self.S):
            m = self.M[:, :, s["off"]:s["off"] + s["T"]].float()
            m = m * 0.1 - 9.3 if BYTES else torch.log(m.square() + EPS)
            c = torch.nn.functional.pad(m.double().cumsum(-1), (1, 0))
            a = self.db[i, :len(s["db"])].long()
            b = (a + int(2 * s["bar"])).clamp(max=s["T"])
            self.look[i, :len(a)] = ((c[:, :, b] - c[:, :, a]) / (b - a)).float().permute(2, 0, 1).reshape(len(a), -1)

    def _pick(self, tab, n, i, g):
        import torch
        return tab[i, (torch.rand(len(i), device=self.dev, generator=g) * n[i]).long()]

    def _far(self, i, ja, g, bars=8.0):
        """A bar of the same song at least `bars` away: mostly the most alike of 24 draws, as the player picks them."""
        import torch
        n = len(i)
        q = (torch.rand(n, 24, device=self.dev, generator=g) * self.ndb[i][:, None]).long()
        c = self.db[i[:, None], q]
        d = (c - ja[:, None]).abs()
        ok = d >= bars * self.bar[i][:, None]
        near = (self.db[i] - ja[:, None]).abs().masked_fill(torch.arange(self.db.shape[1], device=self.dev)[None] >= self.ndb[i][:, None], 1e9)
        u = (self.look[i[:, None], q] - self.look[i, near.argmin(1)][:, None]).abs().mean(-1)          # 2 of 3 times the most alike
        alike = torch.rand(n, 1, device=self.dev, generator=g) < 0.67
        u = torch.where(alike, u, torch.rand(u.shape, device=self.dev, generator=g))
        j = torch.where(ok.any(1), u.masked_fill(~ok, 1e9).argmin(1), d.argmax(1))
        return c.gather(1, j[:, None])[:, 0]

    def _read(self, i, pos, w):
        """Power (b, 80, W) of songs i at frame positions pos (b, W), weights w (b, 3, W) per part."""
        import torch
        T = self.T[i][:, None]
        inside = ((pos >= 0) & (pos < T - 1)).float()
        p = (self.off[i][:, None] + torch.minimum(pos.clamp(min=0), T - 2)).double()
        lo = p.floor().long()
        fr = (p - lo).float()
        b = len(i)
        a0 = self.M[:, :, lo.reshape(-1)].float().view(3, N_MELS, b, W)
        a1 = self.M[:, :, (lo + 1).reshape(-1)].float().view(3, N_MELS, b, W)
        if BYTES:
            a0, a1 = [(torch.exp(a * 0.1 - 9.3) - EPS).clamp(min=0).sqrt() for a in (a0, a1)]
        mag = a0 * (1 - fr)[None, None] + a1 * fr[None, None]
        return (mag.square() * (w * inside[:, None]).permute(1, 0, 2)[:, None]).sum(0).permute(1, 0, 2)

    def _live(self, n, bar, j, g):
        """What the game does to the music all the time, whatever the net's joins are (2026-12-24: the second teacher had only
        heard clean songs, and called the untouched music of a mission broken): parts turned down or out for some bars, the
        whole ducked under a voice. (n, 3, W) gains, the SAME for both of a pair, so only the join tells them apart."""
        import torch
        dev = self.dev
        R = lambda *s: torch.rand(*s, device=dev, generator=g)
        f = torch.arange(W, device=dev, dtype=torch.float32)[None]
        out = torch.ones(n, 3, W, device=dev)
        for _ in range(3):
            on = R(n) < 0.42
            a = j + torch.round((R(n) * 2 - 1) * 5) * bar                                # on a bar line, up to 5 bars either side
            ln = torch.tensor([1., 2., 4., 8., 16.], device=dev)[(R(n) * 5).long()] * bar
            ed = (0.05 + 0.95 * R(n) ** 2) * FPS
            env = ((f - a[:, None]) / ed[:, None]).clamp(0, 1) * (1 - ((f - (a + ln)[:, None]) / ed[:, None]).clamp(0, 1))
            lv = torch.where(R(n) < 0.45, torch.zeros(n, device=dev), 0.2 + 0.7 * R(n))
            what = torch.tensor([[1., 0, 0], [1, 1, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]], device=dev)[
                torch.multinomial(torch.tensor([.38, .22, .22, .09, .09], device=dev), n, True, generator=g)]
            d = 1 - (1 - lv)[:, None] * env * on[:, None]
            out = out * torch.where(what[..., None] > 0, d[:, None], torch.ones_like(d)[:, None])
        sil = out.amax(1, keepdim=True)                                                  # never all of it out: that is the "hole"
        out = torch.where(sil < 0.2, torch.cat([out[:, :2], out[:, 2:].clamp(min=0.6)], 1), out)
        a, ln = R(n) * W, (1.5 + 5 * R(n)) * FPS                                         # a voice: 3-10 dB down for a few seconds
        dip = ((f - a[:, None]) / (0.25 * FPS)).clamp(0, 1) * (1 - ((f - (a + ln)[:, None]) / (0.6 * FPS)).clamp(0, 1))
        db = -(3 + 7 * R(n)) * (R(n) < 0.3)
        return out * 10 ** (dip * db[:, None] / 20)[:, None]

    def batch(self, n, g):
        """n places; each heard whole and with one fault. -> x (2n, 80, W) power, kind (2n): rows k and n + k share the place.
        Song changes come as (on the beat, off the beat) pairs."""
        import torch
        dev = self.dev
        R = lambda *s: torch.rand(*s, device=dev, generator=g)
        i = (R(n) * len(self.S)).long()
        at_sec = R(n) < 0.6
        ja = torch.where(at_sec, self._pick(self.sec, self.nsec, i, g), self._pick(self.db, self.ndb, i, g))
        if EAR:                                                                              # 0-5 s before the map's line, on a bar line
            has = at_sec & (self.ntrans[i] > 0)
            q = self._pick(self.trans, self.ntrans.clamp(min=1), i, g) - 5 * FPS * R(n)
            near = (self.db[i] - q[:, None]).abs().masked_fill(torch.arange(self.db.shape[1], device=dev)[None] >= self.ndb[i][:, None], 1e9).argmin(1)
            ja = torch.where(has, self.db[i, near], self._pick(self.db, self.ndb, i, g))
        f = torch.arange(W, device=dev, dtype=torch.float32)[None]
        j = J + torch.round((R(n) - 0.5) * 24)
        rel = f - j[:, None]
        bar, beat = self.bar[i], self.bar[i] / 4
        lg = self._live(n, bar, j, g) ** 2 if REMIX else torch.ones(n, 3, W, device=dev)   # (weights are power)
        one = lg
        base = ja[:, None] + rel
        whole = self._read(i, base, one)
        kind = torch.multinomial(torch.tensor([0, .22, .14, .13, .14, .10, .07, .20, 0], device=dev), n, True, generator=g)
        jb = self._far(i, ja, g)
        sh = torch.where(R(n) < 0.8, (0.02 + 0.13 * R(n)) * FPS, 0.5 * beat) * torch.where(R(n) < 0.5, -1.0, 1.0)
        # soft edges as the player makes them, or the teacher learns to hear the cut instead of the song (2026-12-24)
        soft = lambda: torch.where(R(n) < 0.25, torch.ones(n, device=dev), (0.05 + 0.95 * R(n) ** 2) * FPS)[:, None]
        fade = torch.where(R(n) < 0.2, (0.5 + 1.5 * R(n)) * bar, soft()[:, 0])[:, None]
        if EAR:                                                                              # as long as the game's long blends
            fade = torch.where(R(n)[:, None] < 0.3, (1 + 7 * R(n)[:, None]) * bar[:, None], fade)
        edge = soft()
        up = lambda x, wd: (x / wd).clamp(0, 1)
        K = lambda *k: torch.isin(kind, torch.tensor(k, device=dev))

        # one song: up to three readings of it, each with its own level in time
        p1, p2 = jb[:, None] + rel, torch.zeros(n, W, device=dev)
        p1 = p1 + torch.where(K(2), sh, torch.zeros_like(sh))[:, None]
        w1 = up(rel, fade)
        w0, w2 = 1 - w1, torch.zeros(n, W, device=dev)
        ln = torch.where(R(n) < 0.7, bar, 2 * bar)[:, None]                                    # insert / stutter: 1 or 2 bars of it
        inn = up(rel + edge / 2, edge) * (1 - up(rel - ln + edge / 2, edge))
        duck = 1 - (0.5 * R(n)[:, None]) ** 2                                                 # the song under it: gone to half
        ins = K(3, 4)[:, None]
        w1 = torch.where(ins, inn, w1)
        w0 = torch.where(ins, 1 - duck * inn, w0)                                           # the song ducked to a fifth (power)
        gap = (torch.floor(R(n) * 5) * bar)[:, None]                                          # stutter: jumps there 0-4 bars later
        r2 = rel - ln - gap
        st = K(4)[:, None]
        w2 = torch.where(st, up(r2 + edge / 2, edge), w2)
        p2 = torch.where(st, jb[:, None] + r2, p2)
        w0 = torch.where(st, w0 * (1 - w2), w0)
        hop = K(5)[:, None]                                                                   # hop: away again after 1-8 s
        aw = torch.round((1.0 + 7.0 * R(n)) * FPS / beat).clamp(min=2) * beat
        r3 = rel - aw[:, None]
        jc = self._far(i, jb, g)
        w2 = torch.where(hop, up(r3, fade), w2)
        p2 = torch.where(hop, jc[:, None] + r3, p2)
        w1 = torch.where(hop, w1 * (1 - w2), w1)
        hl = (0.4 + 1.6 * R(n))[:, None] * FPS
        lv = (0.25 * R(n))[:, None] ** 2
        w0 = torch.where(K(6)[:, None], 1 - (1 - lv) * up(rel, edge) * (1 - up(rel - hl, edge)), w0)
        w1 = torch.where(K(6)[:, None], torch.zeros_like(w1), w1)
        ex = lambda w: w[:, None] * lg
        bad = self._read(i, base, ex(w0)) + self._read(i, p1, ex(w1)) + self._read(i, p2, ex(w2))

        if EAR:                                                                              # a jump on the beat is judged against the same one off it
            c1 = K(1)
            off_ = self._read(i, base, ex(w0)) + self._read(i, p1 + sh[:, None], ex(w1))
            whole = torch.where(c1[:, None, None], bad, whole)
            bad = torch.where(c1[:, None, None], off_, bad)

        # another song, its beat matched: a crossfade or part by part; and the same blend off the beat
        sg = K(7).nonzero()[:, 0]
        if len(sg):
            m = len(sg)
            c = (R(m, 24) * len(self.S)).long()
            r = self.tempo[i[sg]][:, None] / self.tempo[c]
            r = torch.stack([r, r * 2, r / 2])
            q = r.gather(0, (r.log().abs()).argmin(0, keepdim=True))[0]
            cost = q.log().abs() + (c == i[sg][:, None]) * 9
            b_ = cost.argmin(1)
            ib, rate = c.gather(1, b_[:, None])[:, 0], q.gather(1, b_[:, None])[:, 0].clamp(0.8, 1.25)
            jb2 = self._pick(self.db, self.ndb, ib, g)
            L = (torch.tensor([1., 2., 4., 8.], device=dev)[(R(m) * 4).long()] * bar[sg])[:, None]
            rs = rel[sg]
            part = (R(m) < 0.5)[:, None, None]
            ph = up(rs + L, L)                                                                # the blend ends on the bar line
            x_ = torch.sin(ph * math.pi / 2) ** 2
            on_ = torch.floor(R(m, 3) * 4).clamp(max=3) / 4                                    # each part goes over on its own bar
            xs = up((rs + L)[:, None] - on_[..., None] * L[:, None], bar[sg][:, None, None] / 4)
            wb = torch.where(part, xs, x_[:, None].expand(-1, 3, -1))
            a_ = self._read(i[sg], base[sg], (1 - wb) * lg[sg])
            on = a_ + self._read(ib, jb2[:, None] + rs * rate[:, None], wb * lg[sg])
            of = a_ + self._read(ib, jb2[:, None] + (rs + sh[sg][:, None]) * rate[:, None], wb * lg[sg])
            whole, bad = whole.clone(), bad.clone()
            whole[sg], bad[sg] = on, of
        k0 = torch.where(kind == 7, 7, 0)
        k1 = torch.where(kind == 7, 8, kind)
        if EAR:
            k0, k1 = torch.where(kind == 1, 1, k0), torch.where(kind == 1, 2, k1)
        return torch.cat([whole, bad]), torch.cat([k0, k1])


def own_changes(m, me):
    """Frames where a song really changes by itself: lines of its map with a clear change of sound over them (the user heard nothing at
    two places with 0.3-0.4). m: (3, 80, T) magnitude."""
    x = np.log((m.astype(np.float32) ** 2).sum(0) + 1e-3)
    c = np.concatenate([np.zeros((N_MELS, 1)), x.astype(np.float64).cumsum(1)], 1)
    f = lambda a, b: (c[:, b] - c[:, a]) / (b - a)
    out = []
    for v in me.get("sections") or []:
        v = int(v)
        if v - J - 16 < 5 * FPS or v + 1100 > x.shape[1]:
            continue
        d = [f(v + g, v + g + n) - f(v - g - n, v - g) for g, n in ((44, 172), (88, 258))]
        if min(np.sqrt((q ** 2).mean()) for q in d) >= 0.6:
            out.append(v)
    return np.array(out, np.float32)


def _norm(P, g=None, dev=None):
    """Power -> what the net reads; g: training noise (level, a clip that starts late / ends early, a muffled band)."""
    import torch
    x = torch.log(P + EPS)
    ok = torch.ones(x.shape[0], x.shape[-1], dtype=torch.bool, device=x.device)
    if g is not None:
        n = len(x) // 2
        t = torch.arange(W, device=x.device)[None]
        r = lambda *s: torch.rand(*s, device=x.device, generator=g).repeat(*([2] + [1] * (len(s) - 1)))   # both of a pair alike
        cut = r(n, 1) < 0.5
        a, b = (r(n, 1) * (J - 90)).long(), W - (r(n, 1) * (W - J - 170)).long()
        ok = ~cut | ((t >= a) & (t < b))
        f0 = (r(n, 1) * 68).long()
        band = torch.arange(N_MELS, device=x.device)[None]
        hide = (r(n, 1) < 0.4) & (band >= f0) & (band < f0 + 8)
        x = x.masked_fill(hide[..., None], math.log(EPS))
    m = ok[:, None].float()
    mu = (x * m).sum((1, 2), keepdim=True) / (m.sum((1, 2), keepdim=True) * N_MELS).clamp(min=1)
    return ((x - mu) * m)[:, None], ok


def build():
    import torch
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, a, b, stride):
            super().__init__()
            self.f = nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.GroupNorm(8, b), nn.GELU(),
                                   nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.GroupNorm(8, b))
            self.s = nn.Conv2d(a, b, 1, stride, bias=False)

        def forward(self, x):
            return nn.functional.gelu(self.f(x) + self.s(x))

    class CohereNet(nn.Module):
        def __init__(self, d=256):
            super().__init__()
            self.cnn = nn.Sequential(nn.Conv2d(1, 48, 5, 2, 2), nn.GELU(), Block(48, 64, 2), Block(64, 128, (2, 1)), Block(128, 192, 2))                                     # frequency / 16, time / 8 (186 ms)
            self.lin = nn.Linear(192 * 5, d)
            self.pos = nn.Parameter(torch.randn(1, W // 8, d) * 0.02)
            lay = nn.TransformerEncoderLayer(d, 8, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(lay, 5, enable_nested_tensor=False)               # any moment can be held against any other
            self.att, self.head, self.kind = nn.Linear(d, 1), nn.Linear(d, 1), nn.Linear(d, len(KINDS))
            if HEAR:
                self.hear = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, NH))

        def forward(self, x, ok=None, tokens=False):
            h = self.cnn(x)
            h = self.lin(h.flatten(1, 2).transpose(1, 2)) + self.pos
            pad = None
            if ok is not None:
                pad = ~(ok[:, 4::8] | ok[:, ::8])
                pad[:, J // 8] = False
            h = self.tf(h, src_key_padding_mask=pad)
            a = self.att(h).float()
            if pad is not None:
                a = a.masked_fill(pad[..., None], -1e4)
            z = (torch.softmax(a, 1) * h.float()).sum(1)
            if tokens:
                return self.head(z)[:, 0], self.kind(z), z, h
            return self.head(z)[:, 0], self.kind(z)
    return CohereNet()


# ── use in training ─────────────────────────────────────────────────────────
def usable() -> bool:
    try:
        return bool(json.load(open(REPORT, encoding="utf-8"))["pass"]) and os.path.exists(MODEL)
    except (OSError, ValueError, KeyError):
        return False


def load(path: str = MODEL):
    import torch
    net = build().cuda()
    net.load_state_dict(torch.load(path, map_location="cuda", weights_only=False)["state"])
    return net.eval()


def windows(P, ct):
    """P (B, F, 80) power, change points in seconds -> (B, 80, W) power and which frames exist."""
    import torch
    F = P.shape[1]
    c = torch.round(torch.as_tensor(ct, device=P.device, dtype=torch.float32) * FPS).long()
    ix = c[:, None] - J + torch.arange(W, device=P.device)[None]
    ok = (ix >= 0) & (ix < F)
    x = P.gather(1, ix.clamp(0, F - 1)[..., None].expand(-1, -1, P.shape[2])).transpose(1, 2).float()
    return x, ok


def score(net, P, ct, n: int = 64):
    """Logit of "one song going somewhere" around each change point (higher = more of a piece)."""
    import torch
    out = []
    for k in range(0, len(ct), n):
        x, ok = windows(P[k:k + n], ct[k:k + n])
        x = torch.log(x + EPS)
        m = ok[:, None].float()
        mu = (x * m).sum((1, 2), keepdim=True) / (m.sum((1, 2), keepdim=True) * N_MELS).clamp(min=1)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(net(((x - mu) * m)[:, None], ok)[0].float())
    return torch.cat(out)


def family(join: str) -> str | None:
    if join in ("keep", "stem remix", "layer"):
        return None
    return "insert" if join == "insert" else "own" if join.startswith(("in-song", "jump point", "own build")) else "song"


def centred(S, joins, names):
    """(moments, moves) scores -> each move against the moment's other moves of its kind (in-song / insert / another song), in units
    of the overall spread, at most 3. 2026-12-23 user: "I don't think kneecapping the jumping is the issue ... it's choosing how we
    blend those jumps together": so a kind of move is never marked down as a whole, only its rough versions. A move that turned out
    not to exist ("..., stays") says nothing about a join: 0."""
    S = np.asarray(S, np.float32)
    real = np.array([[not n.endswith("stays)") for n in r] for r in names])
    fam = np.array([family(j) or "" for j in joins])
    out = np.zeros_like(S)
    for f in ("own", "insert", "song"):
        ok = real & (fam == f)[None]
        mu = (S * ok).sum(1, keepdims=True) / np.maximum(ok.sum(1, keepdims=True), 1)
        out += np.where(ok, S - mu, 0)
    sd = out[out != 0].std() if (out != 0).any() else 1.0
    return np.clip(out / (sd + 1e-6), -3, 3)


# ── the user's ratings and tonight's named joins, as 24 s windows ───────────────────
def _clip_mel(path, mel, y):
    import torch
    if len(y) < SR * 2:
        return None
    with torch.no_grad():
        return mel(torch.from_numpy(y).cuda())                                               # magnitude (80, T)


def _win(m, t):
    import torch
    x, ok = windows(m.T[None], [t])
    return x[0].half().cpu(), ok[0].cpu()


def rated():
    """Up to 3 joins of every rated clip, its grade, tags and which options beat which. Split by rating, as seam_ft."""
    import torch
    from . import seam_ft as FT
    from .seam import _melspec
    mel = _melspec("cuda")
    lab = torch.load(FT.LAB, weights_only=False, map_location="cpu")                         # grades, tags, pairs and split, already made
    ans = json.load(open(os.path.join(HERE, "review", "ab", "answers.json"), encoding="utf-8"))
    seams = {}

    def note(c, s):
        p = FT._clip_path(c) if c else None
        if p:
            seams.setdefault(os.path.basename(p).lower(), FT._nums(s))                      # by name: two copies of the tree
    for a in ans:
        q, p, m = a.get("quad") or {}, a.get("pair") or {}, a.get("moment") or {}
        for k, c in enumerate(q.get("clips") or []):
            note(c, (q.get("seams") or [])[k] if k < len(q.get("seams") or []) else [4.0])
        for s in ("a", "b"):
            note(p.get("clip_" + s), p.get("seams_" + s) or [p.get("seam") or 4.0])
        for k, c in enumerate(m.get("clips") or []):
            note(c, (m.get("seams") or [])[k] if k < len(m.get("seams") or []) else [])
    X, OK, C, at, t0 = [], [], [], {}, time.time()
    from concurrent.futures import ThreadPoolExecutor
    from .seam import _decode
    name = lambda c: os.path.basename(c["path"].replace("\\", "/")).lower()
    todo = [n for n, c in enumerate(lab["clips"]) if (c["y"] is not None or c["tags"]) and seams.get(name(c))]
    print(len(todo), "rated clips with known joins of", len(lab["clips"]), flush=True)
    for c in lab["clips"]:                                                                   # labels made on Windows, read anywhere
        if not os.path.exists(c["path"]):
            c["path"] = os.path.join(HERE, "review", "ab", "clips", c["path"].replace("\\", "/").split("/clips/")[-1])
    ex, ys, ahead = ThreadPoolExecutor(6), {}, 0                                             # ffmpeg, a few at a time
    for q, n in enumerate(todo):
        while ahead < min(len(todo), q + 24):
            k = todo[ahead]
            ys[k] = ex.submit(_decode, lab["clips"][k]["path"]) if os.path.exists(lab["clips"][k]["path"]) else None
            ahead += 1
        c = lab["clips"][n]
        p = c["path"] if os.path.exists(c["path"]) else None
        s = seams.get(name(c)) or []
        m = _clip_mel(p, mel, ys.pop(n).result()) if p else None
        if m is None:
            continue
        dur = m.shape[-1] / FPS
        s = sorted({round(v, 1) for v in s if 0.3 <= v <= dur - 0.5})
        s = [v for k, v in enumerate(s) if k == 0 or v - s[k - 1] >= 1.0][:3]
        if not s:
            continue
        at[n] = len(C)
        w = [_win(m, v) for v in s]
        C.append({"rows": list(range(len(X), len(X) + len(w))), "y": c["y"], "part": c["part"], "src": c["src"], "tags": c["tags"]})
        X += [v[0] for v in w]
        OK += [v[1] for v in w]
        if q % 200 == 0:
            print(f"{q}/{len(todo)} clips, {len(X)} joins, {time.time() - t0:.0f} s", flush=True)
    P = [(at[a], at[b], q) for a, b, q in lab["pairs"] if a in at and b in at]
    tmp = RATED + ".tmp"
    torch.save({"x": torch.stack(X), "ok": torch.stack(OK), "clips": C, "pairs": P}, tmp)
    os.replace(tmp, RATED)
    print(json.dumps({"clips": len(C), "joins": len(X), "pairs": len(P)}), flush=True)


def exam(played: str, fixed: str, actions: str, lag: float = 239.7):
    """The mission of 2026-12-23 the user listened to. bad = every join and insert; own = the same music where nothing happened;
    twins = (as played, repaired) at the joins the user named and the file with those taken out."""
    import torch
    import soundfile as sf
    import torchaudio
    from .seam import _melspec
    mel, M = _melspec("cuda"), []
    for p in (played, fixed):
        h = sf.SoundFile(p)
        h.seek(int(lag * h.samplerate))
        y = torch.from_numpy(h.read(960 * h.samplerate, dtype="float32").mean(1)).cuda()
        y = torchaudio.functional.resample(y, h.samplerate, SR)
        with torch.no_grad():
            M.append(mel(y))
    from ..analysis import cache_key
    Js, prev, heard = [], None, set()
    for l in open(actions, encoding="utf-8"):
        r = json.loads(l)
        v, c = r["f"] / 44100 - lag, r.get("cue") or {}
        if r["op"] == "commit":
            d = (c.get("route") or {}).get("dur") or c.get("fade") or 0
            k = "song" if c["track"] != prev else "short jump" if d <= 4 else "long blend"
            prev = c["track"]
            heard.add(cache_key(prev) if os.path.exists(prev) else prev)
            Js.append((v + (c.get("delay") or 0), float(d), k))
        elif r["op"] == "accent":
            Js += [(s[1] / 44100 - lag, 2.2, "insert") for s in r["shots"] if "insert" in s[0]]
    Js = [q for q in Js if 10 < q[0] < 930]
    # 2026-12-24: nothing within the whole 24 s (it was 5 s: 75 of 113 "untouched" places had another join in them)
    own = [t for t in np.arange(12, 930, 1.5) if all(not (v - 15.5 < t < v + d + 10.5) for v, d, _ in Js)]
    rows, meta = [], []
    for v, d, k in Js:
        rows.append(_win(M[0], v)); meta.append((k, round(v, 1)))
    for t in own:
        rows.append(_win(M[0], t)); meta.append(("own", float(t)))
    from .. import pathmap
    from .seam import _decode
    lv = float(torch.stack([M[0][:, int(t * FPS)] for t in np.arange(12, 930, 0.5)]).square().mean().sqrt())
    for k in sorted(heard):                                                                  # and the same songs, as loud as the mission
        f, me = os.path.join(HERE, "cache", k + ".json"), os.path.join(MEL_DIR, k + ".json")
        if not (os.path.exists(f) and os.path.exists(me)):
            continue
        m = _clip_mel("", mel, _decode(pathmap.local(json.load(open(f, encoding="utf-8"))["path"])))
        m = m * lv / float(m.float().square().mean().sqrt())
        for t in (json.load(open(me, encoding="utf-8")).get("downbeats") or [])[5::12]:
            if J + 16 < t < m.shape[-1] - (W - J) - 16:
                rows.append(_win(m, t / FPS)); meta.append(("own, from the song", round(t / FPS, 1)))
    for v in (154.3, 484.2, 631.2):
        rows += [_win(M[0], v), _win(M[1], v)]; meta += [("named, as played", v), ("named, repaired", v)]
    torch.save({"x": torch.stack([r[0] for r in rows]), "ok": torch.stack([r[1] for r in rows]), "meta": meta, "songs": sorted(heard)}, EXAM)
    print(sorted(heard), len(Js), "joins,", len(own), "untouched places", flush=True)


# 2026-12-24 user, listening to the exam: "it's really hard to judge with the volume going up and down ... if we want to train volume
# changes, we need to do that in a separate thing". STEADY: joins only. No voice ducking, nothing turned down, no hits; bars of
# another part (inserts) are joins and stay, with the dip of the song under them.
STEADY = os.environ.get("CONDUCTOR_COHERE_STEADY", "0") == "1"
MOVES_LEVEL = ("trim", "layer", "melody", "drums", "scoop", "tone", "stinger", "volume")


def steady(a: dict) -> dict | None:
    """A logged action as the steady version plays it; None = left out."""
    if a["op"] in MOVES_LEVEL:
        return None
    if a["op"] == "accent":
        q = [x for x in a["shots"] if "insert" in x[0]]
        return dict(a, shots=q) if q else None
    return a


def mission(stamp: str, folder: str = EXAMS) -> dict:
    """One mission exactly as it was heard, played again from its log (reconstruct.py: the live player's own code): every join
    and insert, and places of the same mission where nothing happened for 24 s but the live remix (2026-12-24)."""
    import contextlib
    import io
    import torch
    import torchaudio
    from .. import reconstruct as RC
    from ..analysis import cache_key
    from ..players import LocalPlayer
    from .seam import _melspec
    from collections import deque
    torch.set_num_threads(2)
    t0 = time.time()
    acts, blocks = RC.load(stamp)
    if folder.endswith("_steady"):
        acts = [b for b in map(steady, acts) if b]
    g = LocalPlayer(stream=False, log=False)
    has = deque(bool(a["has"]) for a in acts if a["op"] == "deck_rhythm")
    if has:
        g._rhythm_plan = has
    sr, frame, ai, out, diff, live = g.SR, 0, 0, [], [], []
    Js, prev, heard, when, bars = [], None, set(), [], []
    for n, r in zip(blocks["n"], blocks["rms"]):
        n = int(n)
        while ai < len(acts) and acts[ai]["f"] <= frame:
            a = acts[ai]
            with contextlib.redirect_stdout(io.StringIO()):
                sw = RC._apply(g, a)
            if sw is not None:
                c = sw["cue"]
                key = cache_key(RC.track(c["track"]).path)
                d = float((c.get("route") or {}).get("dur") or c.get("fade") or 0)
                Js.append(((frame + sw["lead"]) / sr, d, "song" if key != prev else "short jump" if d <= 4 else "long blend"))
                prev = key
                heard.add(key)
                when.append(((frame + sw["lead"]) / sr, key))
            elif a["op"] == "accent":
                Js += [(s[1] / sr, 2.2, "insert") for s in a["shots"] if "insert" in s[0]]
            ai += 1
        cur = g._current
        if cur is not None and cur.track is not None and not cur.built:                      # bar lines as they go by
            p = cur.pos / sr
            bars += [frame / sr + x - p for x in (cur.track.downbeats or []) if p <= x < p + n / sr]
        with g._lock:
            b = g._block(n)
        diff.append(abs(float(np.sqrt(np.mean(np.square(b)))) - float(r)))
        live.append(float(r))
        out.append(np.asarray(b, np.float32).mean(1))
        frame += n
    y = np.concatenate(out)
    diff, live = np.array(diff), np.array(live)
    same = float((diff <= 1e-3 + 0.05 * live).mean())
    m = _melspec("cpu")(torchaudio.functional.resample(torch.from_numpy(y), sr, SR))
    end = m.shape[-1] / FPS
    e = m.float().sum(0)
    loud = lambda t: float((e[int((t - 9) * FPS):int((t + 14) * FPS)] > e.median() * 1e-3).float().mean()) > 0.95      # music all through
    Js = sorted(q for q in Js if 12 < q[0] < end - 16)
    own, last = [], -9.0
    for t in (np.array(sorted(q for q in bars if 12 <= q < end - 16)) if folder != EXAMS else np.arange(12, end - 16, 0.5)):
        if t - last >= 4 and all(not (v - 15.5 < t < v + d + 10.5) for v, d, _ in Js) and loud(t):
            own.append(float(t)); last = t
    Js = [q for q in Js if loud(q[0])]
    rows = [_win(m, v) for v, _, _ in Js] + [_win(m, t) for t in own]
    meta = [(k, round(v, 1), stamp) for v, _, k in Js] + [("own", t, stamp) for t in own]
    def keys(t):                                                                             # every song in those 24 s
        a = [q for q in when if q[0] <= t - 9.5][-1:] + [q for q in when if t - 9.5 < q[0] < t + 15]
        return sorted({q[1] for q in a})
    if folder != EXAMS and not (Js and own):
        print(json.dumps({"mission": stamp, "skipped": [len(Js), len(own)]}), flush=True)
        return {}
    os.makedirs(folder, exist_ok=True)
    torch.save({"x": torch.stack([r[0] for r in rows]).half(), "ok": torch.stack([r[1] for r in rows]), "meta": meta, "songs": sorted(heard),
                "row songs": [keys(q[1]) for q in meta], "match": same}, os.path.join(folder, stamp + ".pt"))
    rep = {"mission": stamp, "min": round(end / 60, 1), "joins": len(Js), "untouched": len(own), "songs": len(heard),
           "blocks as loud as in the game": round(same, 4), "took s": round(time.time() - t0)}
    print(json.dumps(rep), flush=True)
    return rep


# ── learning ──────────────────────────────────────────────────────────────────
def _auc(pos, neg):
    if not len(pos) or not len(neg):
        return None
    a = np.concatenate([pos, neg])
    o = a.argsort(kind="stable")
    r = np.empty(len(a))
    r[o] = np.arange(1, len(a) + 1)
    return round(float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))), 3)


def _x(P, ok):
    """Stored windows (magnitude, fp16; score() gets power) -> net input."""
    import torch
    x = torch.log(P.float().square() + EPS)
    m = ok[:, None].float()
    mu = (x * m).sum((1, 2), keepdim=True) / (m.sum((1, 2), keepdim=True) * N_MELS).clamp(min=1)
    return ((x - mu) * m)[:, None], ok


def _run(net, P, ok, n=64):
    import torch
    out = []
    for k in range(0, len(P), n):
        x, o = _x(P[k:k + n].cuda(), ok[k:k + n].cuda())
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(net(x, o)[0].float().cpu())
    return torch.cat(out).numpy()


def rated_report(s, D, part):
    """s: one number per stored join; a clip is as good as its worst join."""
    c = [(min(s[r] for r in q["rows"]), q) for q in D["clips"]]
    g = lambda f: np.array([v for v, q in c if q["part"] in part and f(q)])
    pr = [(c[a][0], c[b][0]) for a, b, p in D["pairs"] if p in part]
    smooth = lambda q: "seamless" in q["tags"] or "feels natural" in q["tags"] or "great transition" in q["tags"]
    rough = lambda q: "clunky transition" in q["tags"]
    G, B = g(lambda q: q["y"] is not None and q["y"] >= .99), g(lambda q: q["y"] is not None and q["y"] <= .01)
    return {"good over bad": _auc(G, B), "n": [len(G), len(B)], "smooth over clunky": _auc(g(smooth), g(rough)),
            "n tags": [len(g(smooth)), len(g(rough))], "preferred one higher": round(float(np.mean([a > b for a, b in pr])), 3) if pr else None,
            "n pairs": len(pr)}


def exams(folder: str = EXAMS):
    """Every rebuilt mission in one; None unless all of MISSIONS are there."""
    import torch
    q = []
    for m in MISSIONS:
        f = os.path.join(folder, m + ".pt")
        if not os.path.exists(f):
            print("exam: mission", m, "is not rebuilt", flush=True)
            return None
        q.append(torch.load(f, map_location="cpu", weights_only=False))
    return {"x": torch.cat([d["x"] for d in q]), "ok": torch.cat([d["ok"] for d in q]), "meta": [t for d in q for t in d["meta"]],
            "songs": sorted({k for d in q for k in d["songs"]})}


def real_joins(out_):
    """Joins of older missions as the live player made them, and untouched places of the same missions. Nothing of an exam mission,
    and no window with a song of the exam in it. Windows with a held-back song (val_song) choose between tries. (2026-12-24: the made-up
    faults are far cruder than the real joins: 0.97 on those, 0.64 on the missions)"""
    import torch
    X, O, kind, mis, val, lost = [], [], [], [], [], 0
    fs = [f for f in sorted(glob.glob(os.path.join(JOINS_ST if STEADY else JOINS, "*.pt"))) if os.path.basename(f)[:-3] not in MISSIONS]
    n = 0
    for q, f in enumerate(fs):
        d = torch.load(f, map_location="cpu", weights_only=False)
        ok = [i for i, k in enumerate(d["row songs"]) if k and not set(k) & out_]
        lost += len(d["meta"]) - len(ok)
        k = [d["meta"][i][0] for i in ok]
        if k.count("own") < 2 or len(k) - k.count("own") < 2:
            continue
        X.append(d["x"][ok]); O.append(d["ok"][ok]); kind += k; mis += [n] * len(ok); val += [any(map(val_song, d["row songs"][i])) for i in ok]
        n += 1
    if not X:
        return None
    r = {"x": torch.cat(X), "ok": torch.cat(O), "kind": np.array(kind), "mis": np.array(mis), "val": np.array(val)}
    v, own = r["val"], r["kind"] == "own"
    print("real joins:", n, "older missions;", int((~own & ~v).sum()), "joins and", int((own & ~v).sum()), "untouched places to learn from,",
          int((~own & v).sum()), "and", int((own & v).sum()), "held back;", lost, "left out for the exam's songs", flush=True)
    return r


def real_report(s, R):
    """The held-back older missions: untouched places above joins, each mission on its own, then by kind."""
    v, k, m = R["val"], R["kind"], R["mis"]
    a = []
    for q in np.unique(m[v]):
        w = v & (m == q)
        if (w & (k == "own")).any() and (w & (k != "own")).any():
            a.append((_auc(s[w & (k == "own")], s[w & (k != "own")]), int((w & (k != "own")).sum())))
    own = s[v & (k == "own")]
    return {"all": _auc(own, s[v & (k != "own")]), "within a mission": round(float(np.average([x for x, _ in a], weights=[n for _, n in a])), 3),
            **{q: _auc(own, s[v & (k == q)]) for q in ("short jump", "insert", "long blend", "song") if (v & (k == q)).any()}}


GEN = os.path.join(OUT, "joins_broken2" if EAR else "joins_gen")
EXAMS_ST, JOINS_ST = os.path.join(OUT, "exam_steady"), os.path.join(OUT, "joins_steady")   # both with untouched places on bar lines
Q0, Q1 = 9.3, 0.1                              # stored spectra: ln(power + EPS) in steps of 0.1, one byte


def val_song(k: str) -> bool:
    """Songs no try ever learns from, in any kind of example: a try is chosen on these. (2026-12-24: b3 got 0.91 on held-back
    missions whose songs it knew, 0.68 on songs it had never heard, 0.67 in the exam: it had learned the songs)"""
    import hashlib
    return int(hashlib.md5(k.encode()).hexdigest(), 16) % 6 == 0


def broken(tl, me, rng):
    """The same timeline with everything that comes in 40-150 ms early or late, or half a beat out; None if nothing comes in."""
    s0 = min(tl, key=lambda s: s["t0"])
    base = lambda s: s["key"] == s0["key"] and abs((s["at"] - s["t0"] * s.get("rate", 1.0)) - (s0["at"] - s0["t0"] * s0.get("rate", 1.0))) < 0.02
    sh = rng.uniform(0.04, 0.15) if rng.random() < 0.75 else 30.0 / float(me.get("tempo") or 120)
    sh *= rng.choice((-1, 1))
    out = [s if base(s) else dict(s, at=s["at"] + sh) for s in tl]
    return out if any(not base(s) for s in tl) else None


def gen(shard: int, of: int, places: int, tag: str):
    """The net's OWN moves (conductor_net.candidates_x, the live blend code's twin) in every library song but the exam's: the song
    playing on, and the same place with a join in it. -> joins_gen/<tag>_<shard>.pt. The switches come from the environment."""
    import pickle
    import torch
    from . import conductor_net as CN, gpu_render as G, gpu_routes as GR
    out_ = set(exams()["songs"]) | set(exams(EXAMS_BAR)["songs"]) | set(torch.load(EXAM, map_location="cpu", weights_only=False)["songs"])
    meta, rng = CN._meta(), random.Random(1000 + shard + 10007 * int(os.environ.get("CONDUCTOR_GEN_SEED", "0")))
    keys = sorted(k for k in meta if k in GR.struct() and k not in out_ and meta[k]["len"] > 60)
    real = [m for m in pickle.load(open(CN.DENSE, "rb"))[1] if m.get("src")]
    X, meta_, err, t0 = [], [], 0, time.time()
    for k in keys[shard::of]:
        pool = [q for q in keys if q != k and val_song(q) == val_song(k)]
        todo = []
        for _ in range(places):
            p, age = rng.uniform(12, meta[k]["len"] - 32), rng.uniform(15, 150)
            m = dict(rng.choice(real), key=k, pre=[], cur={"key": k, "t0": 0.0, "at": p - CN.DEC}, pdec=p, song_s=age, changes=0, since_move=age,
                     since_accent=1e9, stretch_s=0.0, plays={k: 1}, blend_left=0.0, pending=False, busy=False, busy_left=0.0, lanes=None,
                     runs=[], acc=[], levels=(1.0, 1.0, 1.0))
            m.pop("ahead_kept_x", None)
            try:
                cs = CN.candidates_x(m, 5, rng, pool)
            except Exception as e:
                err += 1
                if err < 4:
                    print("no moves:", repr(e)[:200], flush=True)
                continue
            by = {}
            for c in cs:
                f = family(c[6])
                if f and not c[0].endswith("stays)") and 9.0 <= c[4] <= 17.0:
                    by.setdefault("jump" if c[6] == "jump point" else f, []).append(c)
            for f, q in by.items():
                c = rng.choice(q)
                if EAR:                                                                      # what comes in, off the beat
                    b = broken(c[1], meta[k], rng)
                    if b:
                        from .join_ear import span
                        a_, d_ = span(c[1], c[4])                                            # where it begins, as the rated clips are cut
                        todo.append((c[1], b, a_, f, c[6], d_, max((v["at"] - u["at"] for u, v in zip(c[1], b)), key=abs)))
                    continue
                todo.append((cs[0][1], c[1], c[4], f, c[6]))
        if not todo:
            continue
        with torch.no_grad():
            P = G.render_batch([t[0] for t in todo] + [t[1] for t in todo], 30.5, chunk=32)
            x, ok = windows(P, [t[2] for t in todo] * 2)
            x = ((torch.log(x + EPS) + Q0) / Q1).round().clamp(0, 255).byte()
            x[~ok[:, None].expand_as(x)] = 0
        n = len(todo)
        X.append(torch.stack([x[:n], x[n:]], 1).cpu())
        a = ok[:n].cpu()
        meta_ += [(k, t[3], t[4], int(a[i].nonzero()[0]), int(a[i].nonzero()[-1]) + 1, *t[5:]) for i, t in enumerate(todo)]
    to = os.environ.get("CONDUCTOR_GEN_TO") or GEN
    os.makedirs(to, exist_ok=True)
    torch.save({"x": torch.cat(X), "meta": meta_}, os.path.join(to, f"{tag}_{shard}.pt"))
    from collections import Counter
    print(json.dumps({"shard": shard, "tag": tag, "pairs": len(meta_), "kinds": Counter(m[1] for m in meta_), "errors": err, "s": round(time.time() - t0)}), flush=True)


def gen_load(out_, folder=None):
    import torch
    fs = sorted(glob.glob(os.path.join(folder or GEN, "*.pt")))
    if not fs:
        return None
    d = [torch.load(f, map_location="cpu", weights_only=False) for f in fs]
    if HEAR:                                                                                 # half of them: room for the songs
        st = 1 if folder else 2
        d = [{"x": e["x"][::st, ..., :W].clone(), "meta": [(*q[:4], min(q[4], W), *q[5:]) for q in e["meta"][::st]]} for e in d]
    m = [q for e in d for q in e["meta"]]
    assert not {q[0] for q in m} & out_, "an exam song among the made joins"
    r = {"x": torch.cat([e["x"] for e in d]).cuda(), "kind": np.array([q[1] for q in m]), "val": np.array([val_song(q[0]) for q in m]),
         "a": torch.tensor([q[3] for q in m], device="cuda"), "b": torch.tensor([q[4] for q in m], device="cuda")}
    print("made with the net's own moves:", len(m), "pairs in", len({q[0] for q in m}), "songs,", int(r["val"].sum()), "pairs held back", flush=True)
    return r


def gen_take(D, i, g=None):
    """pairs i -> (2n, 80, W) power (first the song playing on, then the join) and which frames exist"""
    import torch
    x = D["x"][i]
    t = torch.arange(W, device="cuda")[None]
    ok = ((t >= D["a"][i][:, None]) & (t < D["b"][i][:, None])).repeat(2, 1)
    P = (torch.exp(torch.cat([x[:, 0], x[:, 1]]).float() * Q1 - Q0) - EPS).clamp(min=0)
    return P, ok


def gen_report(net, D):
    import torch
    i = torch.tensor(np.where(D["val"])[0], device="cuda")
    A, B = [], []
    for k in range(0, len(i), 48):
        P, ok = gen_take(D, i[k:k + 48])
        x = torch.log(P + EPS)
        m = ok[:, None].float()
        x = (x - (x * m).sum((1, 2), keepdim=True) / (m.sum((1, 2), keepdim=True) * N_MELS).clamp(min=1)) * m
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            s = net(x[:, None], ok)[0].float().cpu().numpy()
        A.append(s[:len(s) // 2]); B.append(s[len(s) // 2:])
    A, B, k = np.concatenate(A), np.concatenate(B), D["kind"][D["val"]]
    return {"same place": round(float((A > B).mean()), 3), "any place": _auc(A, B), **{q: [round(float((A > B)[k == q].mean()), 3), _auc(A, B[k == q])] for q in np.unique(k)}}


def missions_report(s, E):
    """Joins against untouched places OF THE SAME MISSIONS only (2026-12-24: clean songs made the exam too easy)."""
    k, m = np.array([q[0] for q in E["meta"]]), np.array([q[2] for q in E["meta"]])
    own, J_ = s[k == "own"], ("short jump", "insert", "long blend", "song")
    out = {q: {"untouched places above it": _auc(own, s[k == q]), "n": int((k == q).sum())} for q in J_ if (k == q).any()}
    out["all"], out["untouched"] = _auc(own, s[k != "own"]), int(len(own))
    out["by mission"] = {q: [_auc(s[(m == q) & (k == "own")], s[(m == q) & (k != "own")]), int(((m == q) & (k == "own")).sum()),
                             int(((m == q) & (k != "own")).sum())] for q in MISSIONS}
    rng, js = np.random.default_rng(0), s[k != "own"]
    b = [_auc(rng.choice(own, len(own)), rng.choice(js, len(js))) for _ in range(300)] if len(own) and len(js) else [0]
    out["all, 95 %"] = [round(float(v), 3) for v in np.percentile(b, [2.5, 97.5])]
    return out


def exam_report(s, E):
    k = np.array([m[0] for m in E["meta"]])
    own = s[(k == "own") | (k == "own, from the song")]
    lo = np.percentile(own, 10)                                                              # one in ten of the song's own places falls below
    out = {q: {"ranks the song's own places higher": _auc(own, s[k == q]), "heard as a join": round(float((s[k == q] < lo).mean()), 2),
               "n": int((k == q).sum())} for q in ("short jump", "insert", "long blend", "song") if (k == q).any()}
    a, b = s[k == "named, as played"], s[k == "named, repaired"]
    out["named: repaired one higher"] = f"{int((b > a).sum())} of {len(a)}"
    alls = s[(k != "own") & (k != "own, from the song") & ~np.char.startswith(k.astype(str), "named")]
    out["all"] = _auc(own, alls)
    out["untouched places"] = [int((k == "own").sum()), int((k == "own, from the song").sum())]
    out["mission's own places against the songs'"] = _auc(s[k == "own"], s[k == "own, from the song"])   # 0.5 = no matter where from
    return out


def old_scores(P, ok):
    """What SeamNet (the teacher until now) says to the same joins."""
    import torch
    from . import seam as SN
    from .seam_ft import MODEL_FT
    net = SN.build().cuda()
    net.load_state_dict(torch.load(MODEL_FT, map_location="cuda", weights_only=False)["state"])
    net.eval()
    o = []
    for k in range(0, len(P), 128):
        x = P[k:k + 128, :, J - SN.J:J - SN.J + SN.W].cuda().float().square()
        x = torch.log(x + 1e-4)
        x = x - x.mean((1, 2), keepdim=True)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            o.append(net(x[:, None])[0].float().cpu())
    return torch.cat(o).numpy()


EARS = os.path.join(OUT, "ears.pt")            # the user's ratings of 2026-12-24: 5 blends fine, 17 bad, 18 own transitions good
MARKS = {"yours: good above bad": 0.80, "yours: fine blends above bad ones": 0.70, "older ratings: good above bad": 0.65,
         "unheard songs: own transition above the same one broken": 0.90}                    # set before any EAR try was scored on them


def ears(clips: str, answers: str):
    """The rated clips as windows, only what the user heard; own transitions start where the user put the line."""
    import subprocess
    import torch
    from .seam import _melspec
    a = {q.split(": ", 1)[0].strip().replace("Exam check: ", ""): dict(v.split(" ", 1) for v in q.split(": ", 1)[1].strip().split(", "))
         for q in open(answers, encoding="utf-8").read().strip().replace("Exam check: ", "").split(" | ")}
    own = {}
    for f in glob.glob(os.path.join(clips, "clips_o", "*.json")):
        own.update(json.load(open(f))["pick"])
    X, O, meta, seen, mel = [], [], [], set(), _melspec("cpu")
    todo = [("clips_s", f"{k}_bad", 9.3, "blend", v) for k, v in a["bad clips"].items() if v != "unsure"]
    for k, v in a["own transitions"].items():
        b = float(a["my marks"][k].split("-")[0]) if k in a["my marks"] else own[k]["a"] + 9.3
        q = (own[k]["song"], own[k]["from"], own[k]["to"], round(b))
        if v == "good" and q not in seen:
            seen.add(q)
            todo.append(("clips_o", k, max(b, 2.2), "own", "good"))
    for d, f, t, kind, v in todo:
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", os.path.join(clips, d, f + ".mp3"), "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                           capture_output=True, check=True).stdout
        x, ok = _win(mel(torch.from_numpy(np.frombuffer(r, np.float32).copy())), t)
        X.append(x); O.append(ok); meta.append((kind, v, f))
    torch.save({"x": torch.stack(X), "ok": torch.stack(O), "meta": meta}, EARS)
    from collections import Counter
    print(Counter(m[:2] for m in meta), flush=True)


def ear_exam(names):
    """The tries named, against the marks."""
    import torch
    D, Y = torch.load(RATED, map_location="cpu", weights_only=False), torch.load(EARS, map_location="cpu", weights_only=False)
    k = np.array([f"{a} {b}" for a, b, _ in Y["meta"]])
    va = [q for q in sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(MEL_DIR, "*.npy"))) if val_song(q)]
    B, g = Bank(va), torch.Generator("cuda").manual_seed(99)
    U = [B.batch(48, g) for _ in range(16)]
    for n in names:
        net = load(_try(n) if not os.path.exists(n) else n)
        s, o, z = _run(net, Y["x"], Y["ok"], 16), rated_report(_run(net, D["x"], D["ok"]), D, ("test",)), []
        for P, kd in U:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                v = net(*_norm(P))[0].float()
            z += ((v[:48] > v[48:])[kd[:48] == 0]).tolist()
        bad, fine, own = s[k == "blend bad"], s[k == "blend fine"], s[k == "own good"]
        r = {"yours: good above bad": _auc(np.r_[fine, own], bad), "yours: fine blends above bad ones": _auc(fine, bad),
             "older ratings: good above bad": o["good over bad"], "unheard songs: own transition above the same one broken": round(float(np.mean(z)), 3)}
        rep = {"try": n, **r, "own transitions above bad blends": _auc(own, bad), "older ratings, all": o, "pass": all(r[m] >= v for m, v in MARKS.items())}
        print("EAR " + json.dumps(rep), flush=True)


def hear_data():
    """The rated clips' sound as MERT hears it (cache/tmp/n31/embed.py: 4 layers, 0.2 s ticks) and their spectrograms; no grades."""
    import torch
    J_ = json.load(open(os.path.join(HERE, "cache", "tmp", "n31", "joinset.json"), encoding="utf-8"))["rows"]
    E = torch.load(os.path.join(OUT, "join_mert.pt"), map_location="cpu", weights_only=False)
    Q = torch.load(os.path.join(OUT, "join_mel.pt"), map_location="cpu", weights_only=False)
    ln, Y = torch.tensor(E["len"]), []
    live = (torch.arange(E["x"].shape[2])[None] + 1) * 0.2 <= ln[:, None]
    for l in range(4):
        x = E["x"][:, l].float()
        a = x[live][torch.randperm(int(live.sum()), generator=torch.Generator().manual_seed(1))[:60000]].cuda()
        mu = a.mean(0)
        V = torch.pca_lowrank(a - mu, q=NH // 4, niter=6)[2]
        sd = ((a - mu) @ V).std(0).clamp(min=1e-3)
        Y.append(torch.cat([((x[i:i + 256].cuda() - mu) @ V / sd.mean().clamp(min=1e-3)).half() for i in range(0, len(x), 256)]))
    import hashlib
    va = np.array([int(hashlib.md5("|".join(sorted(map(str, r["songs"]))).encode()).hexdigest(), 16) % 10 == 0 for r in J_])
    return {"y": torch.cat(Y, -1), "live": live.cuda(), "mel": Q["mel"].cuda(), "len": torch.tensor(Q["len"]).cuda(), "va": va}


def hear_take(H, i, c):
    """clips i, window centre at frame c -> power (n, 80, W), frames that exist, MERT per token, tokens that count"""
    import torch
    ix = c[:, None] - J + torch.arange(W, device="cuda")[None]
    ok = (ix >= 0) & (ix < H["len"][i][:, None])
    x = H["mel"][i].float().square().gather(2, ix.clamp(0, H["mel"].shape[2] - 1)[:, None].expand(-1, N_MELS, -1))
    k = ((ix[:, 4::8].float() / FPS) / 0.2).long()
    kc = k.clamp(0, H["y"].shape[1] - 1)
    y = H["y"][i].gather(1, kc[..., None].expand(-1, -1, NH)).float()
    return x, ok, y, ok[:, 4::8] & (k >= 0) & (k < H["y"].shape[1]) & H["live"][i].gather(1, kc)


def _try(name):
    return os.path.join(OUT, "tries", f"cohere_{name}.pt")


def train(steps: int = 24000, n: int = 40, keys=None, until: float | None = None, save: bool = True,
          name: str | None = None, lr: float = 3e-4, wreal: float = 1.0, made: float = 1.0, seed: int = 1, wgen: float = 1.0, rate: float = 1.0) -> dict:
    """name: only a try: models/cohere_<name>.pt and its score on the held-back missions, no exam (sit() gives the chosen one that)."""
    import torch
    F = torch.nn.functional
    torch.backends.cuda.matmul.allow_tf32 = True
    keys = keys or sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(MEL_DIR, "*.npy")))
    E = torch.load(EXAM, map_location="cpu", weights_only=False) if os.path.exists(EXAM) else None
    XM = exams()
    assert not EAR or (wreal == 0 and wgen > 0), "EAR: the game's joins are not called bad (wreal 0), its broken ones are used (wgen)"
    out_ = set(E["songs"] if E else ()) | set(XM["songs"] if XM else ())                                                   # the exam's songs are never learned from
    print("kept out for the exam:", len(out_ & set(keys)), "of", len(out_), "songs", flush=True)
    tr, va = _split([k for k in keys if k not in out_])
    va = [k for k in tr + va if val_song(k)]
    tr = [k for k in keys if k not in out_ and not val_song(k)]
    DG = gen_load(out_) if wgen > 0 else None
    HD = hear_data() if HEAR else None
    # the game's blend above the same one off the beat (2026-12-25: a listener without this liked the broken one better, 63 to 37)
    DB = gen_load(out_, os.path.join(OUT, "joins_broken")) if HEAR else None
    assert not HEAR or rate == 0, "HEAR: the ratings are not learned from here"
    t0 = time.time()
    R = real_joins(out_) if wreal > 0 else None
    if wreal > 0 and R is None:
        raise SystemExit("no real joins to learn from: cohere joins <stamps> first")
    room = torch.cuda.mem_get_info()[0] / 2**20 - (7600 if EAR else 5600 if HEAR else 6400)                                       # what the net and the ratings need
    n_ = int(max(40, room / (2.4 if BYTES else 6.5)))                                                            # ~5 MB a song
    random.Random(3).shuffle(tr)
    A, V = Bank(tr[:n_]), Bank(va[:max(20, min(len(va), n_ // 8))])
    if EAR:
        print("own transitions:", int(A.ntrans.sum()), "in", int((A.ntrans > 0).sum()), "songs;", int(V.ntrans.sum()), "in", int((V.ntrans > 0).sum()), "held-back songs", flush=True)
    print(f"{len(A.S)} songs to learn from, {len(V.S)} held out, {time.time() - t0:.0f} s, "
          f"{torch.cuda.memory_allocated() / 2**30:.1f} GB", flush=True)
    D = torch.load(RATED, map_location="cpu", weights_only=False)
    X_, O_ = (D["x"], D["ok"]) if HEAR else (D["x"].cuda(), D["ok"].cuda())                                                   # ~1 GB
    C = [c for c in D["clips"] if c["part"] == "train" and c["y"] is not None]
    cr = torch.tensor([(c["rows"] * 3)[:3] for c in C], device="cuda")
    cy = torch.tensor([c["y"] for c in C], device="cuda", dtype=torch.float32)
    pr = [(D["clips"][a]["rows"], D["clips"][b]["rows"]) for a, b, p in D["pairs"] if p == "train"]
    pt = torch.tensor([[(a * 3)[:3], (b * 3)[:3]] for a, b in pr], device="cuda")
    if DB is not None:
        btr = torch.tensor(np.where(~DB["val"])[0], device="cuda")
    if DG is not None:
        gtr = torch.tensor(np.where(~DG["val"])[0], device="cuda")
    if R is not None:
        XR, OR = R["x"].cuda(), R["ok"].cuda()
        ms = [q for q in [(np.where(~R["val"] & (R["mis"] == q) & (R["kind"] == "own"))[0], np.where(~R["val"] & (R["mis"] == q) & (R["kind"] != "own"))[0])
              for q in np.unique(R["mis"][~R["val"]])] if len(q[0]) and len(q[1])]
        pad = lambda c: torch.tensor(np.stack([np.resize(q[c], 512) if len(q[c]) <= 512 else q[c][:512] for q in ms]), device="cuda")
        r_own, r_join = pad(0), pad(1)
        wm = torch.tensor([min(len(q[0]), len(q[1])) ** 0.7 for q in ms], device="cuda", dtype=torch.float32)
    torch.manual_seed(seed)
    net = build().cuda()
    ema = build().cuda().eval()
    ema.load_state_dict(net.state_dict())
    bias = torch.nn.Parameter(torch.zeros(2, device="cuda"))
    opt = torch.optim.AdamW([{"params": list(net.parameters())}, {"params": [bias], "weight_decay": 0.0}], lr, weight_decay=0.05, fused=True)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    g, vg = torch.Generator("cuda").manual_seed(seed), torch.Generator("cuda").manual_seed(7)
    val = [tuple(a.cpu() for a in V.batch(48, vg)) for _ in range(12)]
    wrong = torch.tensor(WRONG, device="cuda")
    best, flat, hist = None, 0, []
    if HD is not None:
        htr, hva = [torch.tensor(np.where(q)[0], device="cuda") for q in (~HD["va"], HD["va"])]
    draw = lambda m, k: torch.randint(m, (k,), device="cuda", generator=g)
    npr = 1 if HEAR else 4
    nc = 1 if HEAR else 12 if EAR else 8                                                                    # rated clips a step
    for step in range(1, steps + 1):
        P, kind = A.batch(n, g)
        P = P * 10 ** ((torch.rand(n, device="cuda", generator=g) - 0.8) * 3.0).repeat(2)[:, None, None]
        x, ok = _norm(P, g)
        i, p = draw(len(C), nc), draw(len(pt), npr)
        rows = torch.cat([cr[i].reshape(-1), pt[p].reshape(-1)])
        xr, okr = _x(X_[rows.to(X_.device)].cuda(), O_[rows.to(X_.device)].cuda())
        xs, oks, nr, ng = [x, xr], [ok, okr], 0, 0
        if DG is not None:                                                                   # the same place with and without one of the net's own joins
            ng = 8 if EAR else 10 if HEAR else 24
            pz, hz = gen_take(DG, gtr[draw(len(gtr), ng)])
            pz = pz * 10 ** ((torch.rand(ng, device="cuda", generator=g) - 0.8) * 3.0).repeat(2)[:, None, None]
            xz, oz = _norm(pz, g)
            xs.append(xz * hz[:, None, None]); oks.append(oz & hz)
        nb = 0
        if DB is not None:
            nb = 14
            pz, hz = gen_take(DB, btr[draw(len(btr), nb)])
            pz = pz * 10 ** ((torch.rand(nb, device="cuda", generator=g) - 0.8) * 3.0).repeat(2)[:, None, None]
            xz, oz = _norm(pz, g)
            xs.append(xz * hz[:, None, None]); oks.append(oz & hz)
        if R is not None:                                                                    # an untouched place and a real join, same mission
            nr = 16
            u = torch.multinomial(wm, nr, True, generator=g)
            z = torch.cat([r_own[u, draw(512, nr)], r_join[u, draw(512, nr)]])
            # each nudged by itself, up to a third of a second: where exactly the bar line is must say nothing
            ix = torch.arange(W, device="cuda")[None] + torch.randint(-14, 15, (2 * nr, 1), device="cuda", generator=g)
            hz = OR[z].gather(1, ix.clamp(0, W - 1)) & (ix >= 0) & (ix < W)
            pz = XR[z].float().square().gather(2, ix.clamp(0, W - 1)[:, None].expand(-1, N_MELS, -1))
            xz, oz = _norm(pz, g)
            xs.append(xz * hz[:, None, None]); oks.append(oz & hz)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s, kd = net(torch.cat(xs), torch.cat(oks))
        s, kd = s.float(), kd.float()
        a, b = s[:n], s[n:2 * n]
        cls = (kind == 0) | torch.isin(kind, wrong)
        if EAR:                                                                              # a clean jump: only better than a rough one
            cls = cls & (kind != 1)
        tgt = torch.where(kind == 0, 1.0, torch.where(kind == 1, 0.3, 0.0))                   # a clean jump on the beat is no crime
        l1 = F.binary_cross_entropy_with_logits(s[:2 * n][cls], tgt[cls])
        l2 = F.softplus(1.0 - (a - b)).mean()                                                # the same place: whole above broken
        r = s[2 * n:2 * n + len(rows)]
        worst = lambda q: -torch.logsumexp(-q, -1)
        c = worst(r[:3 * nc].view(nc, 3))
        l3 = F.binary_cross_entropy_with_logits(c * bias[1].exp() + bias[0], cy[i])          # the user's grades, on their own scale
        q = worst(r[3 * nc:].view(npr, 2, 3))
        l4 = F.softplus(-(q[:, 0] - q[:, 1])).mean()
        loss = made * (l1 + 0.5 * l2 + 0.2 * F.cross_entropy(kd[:2 * n], kind)) + rate * (0.6 * l3 + 0.5 * l4)
        if ng:
            q = s[2 * n + len(rows):][:2 * ng]
            loss = loss + wgen * F.softplus(1.0 - (q[:ng] - q[ng:])).mean()
        if nb:
            q = s[2 * n + len(rows) + 2 * ng:][:2 * nb]
            loss = loss + 1.5 * F.softplus(1.0 - (q[:nb] - q[nb:])).mean()
        if nr:
            q = s[2 * n + len(rows) + 2 * ng + 2 * nb:]
            loss = loss + wreal * F.softplus(1.0 - (q[:nr] - q[nr:])).mean()                 # ranked only: a real join may well be fine
        if HD is not None:
            i = htr[draw(len(htr), 20)]
            c = (torch.rand(20, device="cuda", generator=g) * HD["len"][i]).long()
            xh, oh, yh, mh = hear_take(HD, i, c)
            xh = xh * 10 ** ((torch.rand(20, device="cuda", generator=g) - 0.8) * 3.0)[:, None, None]
            xh = torch.log(xh + EPS)
            m_ = oh[:, None].float()
            xh = (xh - (xh * m_).sum((1, 2), keepdim=True) / (m_.sum((1, 2), keepdim=True) * N_MELS).clamp(min=1)) * m_
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hh = net.hear(net(xh[:, None], oh, True)[3])
            lh = ((hh.float() - yh).square() * mh[..., None]).sum() / (mh.sum() * NH).clamp(min=1)
            loss = loss + 2.0 * lh
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if torch.isfinite(gn):
            opt.step()
        sch.step()
        with torch.no_grad():
            d = min(0.999, step / (step + 20))
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.lerp_(pn, 1 - d)
        every = max(1, min(max(1000, steps // 12) if EAR else 1000, steps // 2))
        if step % every == 0 or step == steps:
            ps, ks = [], []
            for vP, vk in val:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    ps.append(ema(*_norm(vP.cuda()))[0].float().cpu().numpy())
                ks.append(vk.numpy())
            m = 48
            pr_ = {k: [] for k in KINDS[1:] + ("jump / off",)}
            for p_, k_ in zip(ps, ks):
                for u in range(m):
                    pr_[KINDS[k_[u]] + " / off" if k_[u] == 1 else KINDS[k_[m + u]]].append(p_[u] > p_[m + u])
            per = {k: round(float(np.mean(v)), 3) for k, v in pr_.items() if v}
            sr = _run(ema, D["x"], D["ok"])
            rv = rated_report(sr, D, ("val",))
            sc = float(np.mean(list(per.values()))) + (rv["good over bad"] or .5) + 0.5 * (rv["preferred one higher"] or .5)
            rr = None
            if EAR:                                                                          # the user's ratings choose
                sc += 3 * (rv["good over bad"] or .5)
            if R is not None:                                                                # the older missions held back weigh the most
                rr = real_report(_run(ema, R["x"], R["ok"], 128), R)
                sc += 3 * rr["all"]
            if DG is not None:
                gr = gen_report(ema, DG)
                rr = {**(rr or {}), "own moves": gr}
                if DB is not None:
                    br = gen_report(ema, DB)
                    rr["as played above broken"] = {k: v for k, v in br.items() if k != "any place"}
                    sc += 3 * br["same place"]
                sc += (1 if EAR else 2) * (gr["same place"] if EAR else gr["any place"])
            if HD is not None:
                a_, b_ = 0.0, 0.0
                for q in range(0, len(hva), 64):
                    xh, oh, yh, mh = hear_take(HD, hva[q:q + 64], torch.full((len(hva[q:q + 64]),), J, device="cuda"))
                    x1 = torch.log(xh + EPS)
                    m_ = oh[:, None].float()
                    x1 = (x1 - (x1 * m_).sum((1, 2), keepdim=True) / (m_.sum((1, 2), keepdim=True) * N_MELS).clamp(min=1)) * m_
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        hh = ema.hear(ema(x1[:, None], oh, True)[3]).float()
                    a_, b_ = a_ + float((hh - yh)[mh].square().sum()), b_ + float(yh[mh].square().sum())
                r2 = round(1 - a_ / b_, 3)
                rr = {**(rr or {}), "hears like MERT, new songs": r2}
                sc += 3 * r2 - (rv["good over bad"] or .5) - 0.5 * (rv["preferred one higher"] or .5)      # no rating chooses either
            hist.append({"real val": rr, "step": step, "loss": round(loss.item(), 3), "whole beats": per, "rated val": rv, "score": round(sc, 3)})
            print(f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, step {step} loss {loss.item():.3f} whole beats {per} rated {rv} REAL {rr} {time.time() - t0:.0f} s", flush=True)
            if best is None or sc > best[0] + 1e-3:
                best, flat = (sc, step, {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}), 0
                if save:
                    torch.save({"state": best[2], "step": step}, (_try(name) if name else MODEL) + ".tmp")
            else:
                flat += 1
            if flat >= 6 or (until and time.time() > until):
                print("flat for 6 looks: stopping" if flat >= 6 else "out of time: stopping", flush=True)
                break
    if name:
        h = next(h for h in hist if h["step"] == best[1])
        rep = {"try": name, "real val": h["real val"], "rated val": h["rated val"], "held-out songs": h["whole beats"], "best step": best[1],
               "settings": [steps, lr, wreal, made, seed, wgen, rate], "minutes": round((time.time() - t0) / 60, 1)}
        os.replace(_try(name) + ".tmp", _try(name))
        json.dump({**rep, "history": hist}, open(_try(name)[:-3] + ".json", "w", encoding="utf-8"), indent=1)
        print("TRY " + json.dumps(rep), flush=True)
        return rep
    ema.load_state_dict(best[2])
    return _exam(ema, D, E, XM, {"best step": best[1], "minutes": round((time.time() - t0) / 60, 1),
                                 "held-out songs": next(h for h in hist if h["step"] == best[1])["whole beats"]}, hist, save)


def sit(name: str) -> dict:
    """The one try chosen on the held-back missions sits the exam (same marks as ever); passed or not, it becomes models/cohere.pt."""
    import shutil
    import torch
    D = torch.load(RATED, map_location="cpu", weights_only=False)
    E = torch.load(EXAM, map_location="cpu", weights_only=False) if os.path.exists(EXAM) else None
    h = json.load(open(_try(name)[:-3] + ".json", encoding="utf-8"))
    shutil.copy2(_try(name), MODEL + ".tmp")
    return _exam(load(_try(name)), D, E, exams(), {k: v for k, v in h.items() if k != "history"}, h["history"], True)


def _exam(ema, D, E, XM, first, hist, save) -> dict:
    sr, so = _run(ema, D["x"], D["ok"]), old_scores(D["x"], D["ok"])
    rep = {**first, "rated test, new": rated_report(sr, D, ("test",)), "rated test, SeamNet": rated_report(so, D, ("test",))}
    if E is not None:                                                                        # for comparison with 2026-12-24's tries only
        rep["the old exam, new"] = exam_report(_run(ema, E["x"], E["ok"]), E)
    a, b = rep["rated test, new"], rep["rated test, SeamNet"]
    q = lambda r: (r["good over bad"] or .5) + (r["preferred one higher"] or .5)
    why = []
    if q(a) < q(b) - 0.03:
        why.append("agrees less with the user's ratings than SeamNet")
    if XM is None:
        why.append("the missions of the exam are not rebuilt")
    else:                                                                                    # same marks as before, harder questions
        e = rep["missions, new"] = missions_report(_run(ema, XM["x"], XM["ok"]), XM)
        o = rep["missions, SeamNet"] = missions_report(old_scores(XM["x"], XM["ok"]), XM)
        if (e["all"] or 0) < max(0.75, (o["all"] or 0)):
            why.append("doesn't hear the missions' joins")
        if min((e.get(k) or {}).get("untouched places above it") or 0 for k in ("short jump", "insert")) < 0.7:
            why.append("still passes short jumps or inserts")
        XB = exams(EXAMS_BAR)                                                                # and again with every window on a bar line
        if XB is None:
            why.append("the bar-line exam is not built")
        else:
            e = rep["bar lines, new"] = missions_report(_run(ema, XB["x"], XB["ok"]), XB)
            rep["bar lines, SeamNet"] = missions_report(old_scores(XB["x"], XB["ok"]), XB)
            if (e["all"] or 0) < 0.75:
                why.append("bar lines: doesn't hear the missions' joins")
            if min((e.get(k) or {}).get("untouched places above it") or 0 for k in ("short jump", "insert")) < 0.7:
                why.append("bar lines: still passes short jumps or inserts")
    rep["pass"], rep["why not"], rep["history"] = not why, why, hist
    if save:
        json.dump(rep, open(REPORT, "w", encoding="utf-8"), indent=1)
        os.replace(MODEL + ".tmp", MODEL)
    print(json.dumps({k: v for k, v in rep.items() if k != "history"}, indent=1), flush=True)
    return rep


def main(a: list) -> int:
    from .gpu import job
    cmd = a[0] if a else ""
    if cmd == "mission":                                                                     # no graphics card: the player's own code
        for m in a[1:] or MISSIONS:
            mission(m)
        return 0
    if cmd in ("exam_bar", "exam_steady"):
        for m in a[1:] or MISSIONS:
            mission(m, EXAMS_BAR if cmd == "exam_bar" else EXAMS_ST)
        return 0
    if cmd in ("joins", "joins_steady"):                                                                       # older missions, to learn from
        for m in a[1:]:
            assert m not in MISSIONS, "an exam mission is never learned from"
            try:
                to = JOINS_ST if cmd == "joins_steady" else JOINS
                if not os.path.exists(os.path.join(to, m + ".pt")):
                    mission(m, to)
            except Exception as e:                                                           # a song that is gone, a log of an older kind
                print(json.dumps({"mission": m, "failed": f"{type(e).__name__}: {e}"[:200]}), flush=True)
        return 0
    with job("cohere " + cmd, need_mb=3000):
        if cmd == "rated":
            rated()
        elif cmd == "ears":
            ears(a[1], a[2])
        elif cmd == "ear_exam":
            ear_exam(a[1:])
        elif cmd == "exam":
            exam(*a[1:4])
        elif cmd == "smoke":
            ks = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(MEL_DIR, "*.npy")))
            train(int(a[1]) if len(a) > 1 else 60, keys=ks[:int(a[2]) if len(a) > 2 else 60], save=False)
        elif cmd == "try":                                                                       # try NAME [steps lr wreal made seed]
            os.makedirs(os.path.join(OUT, "tries"), exist_ok=True)
            v = a[2:] + ["14000", "3e-4", "1", "1", "1", "1", "1"][len(a) - 2:]
            train(int(v[0]), n=16 if EAR or HEAR else 24 if float(v[5]) > 0 else 40, name=a[1], lr=float(v[1]), wreal=float(v[2]), made=float(v[3]), seed=int(v[4]), wgen=float(v[5]), rate=float(v[6]))
        elif cmd == "gen":
            gen(int(a[1]), int(a[2]), int(a[3]), a[4])
        elif cmd == "sit":
            sit(a[1])
        elif cmd == "train":
            train(int(a[1]) if len(a) > 1 else 24000)
        else:
            print(__doc__)
            return 1
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main(sys.argv[1:]))
