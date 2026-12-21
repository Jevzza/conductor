"""Song event map (2026-12-11, training-only teacher; never shipped).

The songs already hold every in-song move done right: how a chill part turns into a drop, where the drums leave for a
breakdown, what a fill or a riser does before a new section. This labels them on each song's own bar grid so the
Conductor net can learn the moves (what the song does, and how) from the songs themselves, without ratings.

Per bar, from the per-stem spectrograms (drums / bass / everything else; cache/nn/mel) on the GPU:
  stems on/off (relative to the song's own loud parts), loudness rank within the song, brightness.
Sections (bar runs):  intro, outro, breakdown (drums gone, the rest carries on), build (rising into a drop), drop
                      (drums + bass slam back in / big energy jump on a downbeat), peak (loudest, everything on),
                      chill (quiet), groove (the rest), hook (the song's hook, from the song map)
Events (moments):     drop, fill, riser, impact, vocal shout (the one-shots already cut out of the stems), drums out,
                      drums in
Natural moves:        every section change inside the song: from -> to, and what the song did in the 2 bars before
                      (drums dropped out, a fill, a riser, an impact on the downbeat, energy change)

  python -m conductor.nn.song_events all              every song -> cache/nn/song_events.pkl
  python -m conductor.nn.song_events keys k1 k2 ...   just these (review) -> printed + cache/nn/song_events_review.json
"""
from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np

from .seam import HERE, MEL_DIR
from .gpu_render import FPS

OUT = os.path.join(HERE, "cache", "nn", "song_events.pkl")
REVIEW = os.path.join(HERE, "cache", "nn", "song_events_review.json")
STEMS_DIR = os.path.join(HERE, "cache", "stems")
ON_DB = 14.0          # a stem is "on" in a bar when within this many dB of its own loud level (90th pct of bars)
DROP_JUMP = 0.25      # loudness-rank jump (0..1 within the song) that makes a downbeat a drop


def _bars(db, n_frames):
    db = np.asarray(db, float)
    end = n_frames / FPS
    db = db[db < end - 0.5]
    if len(db) < 8:
        return None
    nxt = np.r_[db[1:], min(end, db[-1] + np.median(np.diff(db)))]
    return np.stack([db, nxt], 1)


def _dev():
    from .gpu import device
    return device()


def bar_feats(key, db):
    """(bars, feats): drums/bass/other dB, total dB, brightness - one GPU pass per song."""
    import torch
    M = torch.from_numpy(np.load(os.path.join(MEL_DIR, key + ".npy"))).to(_dev()).float()     # (3, 80, T) magnitude
    B = _bars(db, M.shape[-1])
    if B is None:
        return None, None, None, None
    P = M ** 2                                                                              # power
    f0 = torch.tensor((B[:, 0] * FPS).astype(int), device=M.device).clamp(0, M.shape[-1] - 1)
    f1 = torch.tensor((B[:, 1] * FPS).astype(int), device=M.device).clamp(1, M.shape[-1])
    cs = torch.cat([torch.zeros_like(P[..., :1]), P.cumsum(-1)], -1)                       # (3, 80, T+1)
    per = (cs[..., f1] - cs[..., f0]) / (f1 - f0).clamp_min(1).float()                      # (3, 80, bars)
    stem = 10 * torch.log10(per.sum(1) + 1e-9)                                              # (3, bars)
    tot = 10 * torch.log10(per.sum((0, 1)) + 1e-9)
    w = torch.arange(80, device=M.device).float()
    bright = (per.sum(0) * w[:, None]).sum(0) / per.sum((0, 1)).clamp_min(1e-9) / 80.0
    # 2026-12-11 v2: how busy each stem is (onset flux), the top end of "everything else" (risers live there), and
    # the "everything else" stem per beat in 20 bands (melody/hook shape, for repetition)
    L = torch.log(M + 1e-4)
    flux = torch.relu(L[..., 1:] - L[..., :-1]).mean(1)                                    # (3, T-1)
    fc = torch.cat([torch.zeros_like(flux[:, :1]), flux.cumsum(-1)], -1)
    g1 = f1.clamp(max=flux.shape[-1])
    fx = (fc[:, g1] - fc[:, f0.clamp(max=flux.shape[-1] - 1)]) / (g1 - f0).clamp_min(1).float()  # (3, bars)
    hi = 10 * torch.log10(per[2, 56:].sum(0) + 1e-9)                                        # other stem, top bands
    beat = []
    Lo = L[2].reshape(20, 4, -1).mean(1)                                                    # (20, T)
    for q in range(4):                                                                      # 4 beats per bar
        a0 = (f0 + (f1 - f0) * q // 4).clamp(0, Lo.shape[-1] - 1)
        a1 = (f0 + (f1 - f0) * (q + 1) // 4).clamp(1, Lo.shape[-1])
        cq = torch.cat([torch.zeros_like(Lo[:, :1]), Lo.cumsum(-1)], -1)
        beat.append((cq[:, a1] - cq[:, a0]) / (a1 - a0).clamp_min(1).float())               # (20, bars)
    BM = torch.cat(beat, 0).T                                                               # (bars, 80)
    F = torch.cat([stem, tot[None], bright[None], fx, hi[None]], 0).T.cpu().numpy()        # (bars, 9)
    # 2026-12-11 v3 hits: a sharp drums+bass transient far above its 2 s surroundings, loud, then decaying;
    # length = until its energy halves
    import torch.nn.functional as Fn
    env = flux[:2].sum(0)                                                                   # (T-1,)
    loc = Fn.avg_pool1d(env[None, None], 87, 1, 43, count_include_pad=False)[0, 0]
    mx = Fn.max_pool1d(env[None, None], 345, 1, 172)[0, 0]                                 # the biggest in +-4 s
    pw = P[:2].sum((0, 1))[1:]
    loud_ = pw > torch.quantile(pw.float(), 0.6)
    pk = torch.where((env >= mx) & (env > 6.0 * loc) & (env > torch.quantile(env, 0.995)) & loud_)[0].cpu().numpy()
    dbs = np.asarray(db, float)
    pk = [f for f in pk if len(dbs) and np.min(np.abs(dbs - (f + 1) / FPS)) < 0.12]          # lands on a downbeat
    pwc = pw.cpu().numpy()
    hits = []
    for f in pk:
        h = f
        while h < len(pwc) - 1 and h - f < 2 * FPS and pwc[h] > 0.5 * pwc[f]:
            h += 1
        hits.append((float((f + 1) / FPS), float(max(0.1, (h - f) / FPS))))
    del M, P, cs, L, flux, fc
    return B, F, BM.cpu().numpy(), hits


def _runs(mask):
    """[(i0, i1)] runs of True (i1 exclusive)."""
    out, i = [], 0
    n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def label(key, st):
    """{'bars': [[t0, t1]], 'on': {stem: [0/1]}, 'level': [0..1], 'sections': [(t0, t1, label)],
    'events': [(t, type, detail)], 'moves': [{...}]} for one song."""
    B, F, BM, hits = bar_feats(key, st["db"])
    if B is None:
        return None
    n = len(B)
    loud = np.percentile(F[:, :3], 90, axis=0)
    on = F[:, :3] > (loud - ON_DB)                                    # drums, bass, other
    rank = np.argsort(np.argsort(F[:, 3])) / max(1, n - 1)            # loudness rank within the song, 0..1
    lev = np.convolve(rank, np.ones(2) / 2, "same")                   # 2-bar smoothed level
    drums, bass, other = on[:, 0], on[:, 1], on[:, 2]
    # bar-level stem states, steadied: a change counts once the new state holds 2 bars
    def steady(x):
        y = x.copy()
        for i in range(1, n - 1):
            if x[i] != x[i - 1] and x[i] != x[i + 1]:
                y[i] = x[i - 1]
        return y
    drums, bass, other = steady(drums), steady(bass), steady(other)
    d_runs = [r for r in _runs(drums) if r[1] - r[0] >= 4]
    first = d_runs[0][0] if d_runs else 0                            # drums settle in (intro before)
    last = d_runs[-1][1] if d_runs else n                             # drums leave for good (outro after)

    # 1. sections: the song map's section lines + lasting drum changes (>= 4 bars) on the bar grid, min 4 bars
    cuts = {0, n}
    for s0, _, _, _ in st["sec"]:
        j = int(np.argmin(np.abs(B[:, 0] - s0)))
        if abs(B[j, 0] - s0) < 1.0:
            cuts.add(j)
    for a, b in _runs(drums) + _runs(~drums):
        if b - a >= 4:
            cuts.update((a, b))
    if 0 < first:
        cuts.add(first)
    if last < n:
        cuts.add(last)
    cuts = sorted(cuts)
    segs = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if segs and (b - a < 4 or segs[-1][1] - segs[-1][0] < 4) and a not in (first, last):
            segs[-1][1] = b                                           # too short: joins the one before
        else:
            segs.append([a, b])

    # 2. label each section from its stems and loudness
    def kind(a, b):
        fd, fb, fo, r = drums[a:b].mean(), bass[a:b].mean(), other[a:b].mean(), rank[a:b].mean()
        if b <= first:                                                # no drums yet since the start
            return "intro"
        if a >= last:                                                 # the drums have gone for good
            return "outro"
        if fd < 0.35 and (fb >= 0.5 or fo >= 0.6):
            return "breakdown"
        if r >= 0.72 and fd >= 0.6:
            return "peak"
        if r <= 0.35:
            return "chill"
        return "groove"
    lab = np.array(["groove"] * n, dtype=object)
    for a, b in segs:
        lab[a:b] = kind(a, b)

    # 3. drops: a section that starts with the drums in and clearly louder than the 2 bars before it
    ev, drops = [], []
    for a, b in segs:
        if a < 2 or lab[a] in ("intro", "outro", "breakdown", "chill") or not drums[a]:
            continue
        before, now_ = rank[a - 2:a].mean(), rank[a:min(b, a + 2)].mean()
        if now_ - before >= 0.2 or (not drums[a - 1] and now_ >= 0.5):
            drops.append(a)
            ev.append((float(B[a, 0]), "drop", f"level {before:.2f} -> {now_:.2f}"))
    # 4. builds: the 2-4 bars running up into a drop, where the level climbs (a breakdown stays a breakdown)
    for a in drops:
        k = a
        while k > max(0, a - 4) and rank[k - 1] <= rank[min(k, n - 1)] + 0.05 and lab[k - 1] not in ("intro", "breakdown"):
            k -= 1
        if a - k >= 2:
            lab[k:a] = "build"
    # 4b. 2026-12-11 user: "builds are being treated as breakdowns". A drums-out stretch that climbs into the drums
    # coming back is a build (all of it, or the climbing tail of it) - a breakdown sits level or falls.
    hiF = F[:, 8]
    for i0, i1 in _runs(lab == "breakdown"):
        if i1 >= n or i1 < 2:
            continue
        if not (i1 in drops or (drums[i1] and rank[i1] - rank[i1 - 1] >= 0.1)):
            continue
        k = i1 - 1
        while k > i0 and (rank[k - 1] <= rank[k] + 0.04 or hiF[k - 1] <= hiF[k] + 0.3):
            k -= 1
        if i1 - k >= 2 and (rank[i1 - 1] - rank[k] >= 0.12 or hiF[i1 - 1] - hiF[k] >= 2.5):
            lab[k:i1] = "build"
            if i1 not in drops and rank[i1:i1 + 2].mean() - rank[i1 - 2:i1].mean() >= 0.08:
                drops.append(i1)
                ev.append((float(B[i1, 0]), "drop", f"level {rank[i1 - 2:i1].mean():.2f} -> {rank[i1:i1 + 2].mean():.2f}"))
    # drums out / in (lasting changes only), one-shots
    for a, b in _runs(drums):
        if b - a >= 2 and first <= a < last and a > 0:
            ev.append((float(B[a, 0]), "drums in", ""))
        if b - a >= 2 and first < b < last:
            ev.append((float(B[b, 0]), "drums out", ""))
    try:
        co = json.load(open(os.path.join(STEMS_DIR, key + "_callouts.json"), encoding="utf-8"))["callouts"]
    except (OSError, ValueError, KeyError):
        co = []
    seen = []
    for c in sorted(co, key=lambda c: -c.get("score", 0)):            # one per type per 2 s, strongest first
        t, ty = float(c["t"]), c["type"]
        if any(ty == s_[1] and abs(t - s_[0]) < 2.0 for s_ in seen):
            continue
        seen.append((t, ty))
        ev.append((t, {"shout": "vocal shout"}.get(ty, ty), c.get("source", "")))
    ev.sort()
    secs = []
    i = 0
    while i < n:
        j = i
        while j < n and lab[j] == lab[i]:
            j += 1
        secs.append((float(B[i, 0]), float(B[j - 1, 1]), str(lab[i]), int(j - i)))
        i = j
    # natural moves: every section change; what the song did in the 2 bars before it
    moves = []
    for a, b in zip(secs[:-1], secs[1:]):
        t = b[0]
        ib = int(np.searchsorted(B[:, 0], t - 1e-3))
        pre = range(max(0, ib - 2), ib)
        did = []
        rd = on[:, 0]                                                 # raw bars: a 1-bar drum drop IS the trick
        if any(not rd[k] for k in pre) and rd[ib] and rd[max(0, ib - 3)]:
            did.append("drums dropped out just before it")
        for (te, ty, _) in ev:
            if ty in ("fill", "riser") and t - 2 * (B[ib, 1] - B[ib, 0]) - 0.1 <= te <= t + 0.1:
                did.append(f"{ty} into it")
            if ty in ("impact", "drop") and abs(te - t) <= 0.25:
                did.append(f"{ty} on the downbeat")
        moves.append({"t": t, "from": a[2], "to": b[2], "level": [round(float(lev[max(0, ib - 1)]), 2), round(float(lev[ib]), 2)],
                      "did": sorted(set(did))})
    co = list(co) + [{"type": "impact", "t": t, "len": L, "source": "stem transient"} for t, L in hits
                     if not any(c["type"] == "impact" and abs(c["t"] - t) < 0.3 for c in co)]
    det = _details(key, B, F, BM, on, drums, bass, other, rank, lab, secs, ev, drops, co, first, last)
    return dict({"bars": B.round(3).tolist(), "on": {"drums": drums.astype(int).tolist(), "bass": bass.astype(int).tolist(),
                 "other": other.astype(int).tolist()}, "level": np.round(rank, 3).tolist(), "sections": secs,
                 "events": ev, "moves": moves}, **det)


_MERT = None
MERT_TICK = 0.4
FEAT_NAMES = (["sec_" + x for x in ("intro", "chill", "groove", "build", "peak", "breakdown", "outro")] +
              ["sec_pos", "sec_bars_left", "phrase_pos4", "phrase_pos8", "drums_db", "bass_db", "other_db", "drums_on",
               "bass_on", "other_on", "level", "level_trend", "bright", "bright_trend", "drums_busy", "bass_busy",
               "other_busy", "top_end", "riser", "riser_progress", "fill", "impact", "vocal", "hook", "hook_occ",
               "drop_here", "drop_next_bar", "bars_to_drop", "repeat_sim", "drums_out_run", "bass_out_run", "melody_out_run",
               "bridge"])


def _mert_bars(key, B):
    """MERT's description (48 dims, cached for the library) averaged per bar, or None."""
    global _MERT
    if _MERT is None:
        import torch
        p = os.path.join(HERE, "cache", "nn", "mert_lib.pt")
        _MERT = torch.load(p, weights_only=False) if os.path.exists(p) else {}
    E = _MERT.get(key)
    if E is None:
        return None
    E = E.float().numpy()
    out = np.zeros((len(B), E.shape[1]), np.float32)
    for i, (t0, t1) in enumerate(B):
        a, b = int(t0 / MERT_TICK), max(int(t0 / MERT_TICK) + 1, int(t1 / MERT_TICK))
        if a < len(E):
            out[i] = E[a:min(b, len(E))].mean(0)
    return out


def _z(x):
    return (x - x.mean(0)) / (x.std(0) + 1e-6)


def _details(key, B, F, BM, on, drums, bass, other, rank, lab, secs, ev, drops, co, first, last):
    """2026-12-11 user: lengths for every event (where a riser starts and ends), real hooks, and a verbose account of
    what the song is doing in every bar - for the review page and as per-bar features for the net."""
    n = len(B)
    bar_t = B[:, 0]
    bar_of = lambda t: int(np.clip(np.searchsorted(bar_t, t + 1e-3) - 1, 0, n - 1))
    sec_starts = sorted({s[0] for s in secs[1:]})
    spans = []                                                        # (t0, t1, type, detail)
    # risers: the top end of "everything else" climbing bar after bar into a section change / drop
    hiF, br = F[:, 8], F[:, 4]
    i = 0
    riser_bar = np.zeros(n)
    riser_prog = np.zeros(n)
    while i < n - 1:
        j = i
        while j < n - 1 and other[j + 1] and (hiF[j + 1] - hiF[j] >= 0.8 or br[j + 1] - br[j] >= 0.01) and hiF[j + 1] >= hiF[j]:
            j += 1
        # a riser has to climb >= 4 dB over >= 2 bars, start from a sounding top end (not a fade-in from silence),
        # and lead INTO something: a section change, a drop or the drums returning within a bar of its end
        lands = any(j + 1 <= x <= j + 2 for x in [k for k in range(1, n) if lab[k] != lab[k - 1]] + list(drops)
                    + [k for k in range(1, n) if drums[k] and not drums[k - 1]])
        if j - i >= 1 and hiF[j] - hiF[i] >= 4.0 and hiF[i] > hiF.max() - 30 and lands:
            spans.append((float(B[i, 0]), float(B[j, 1]), "riser", f"{j - i + 1} bars, top end +{hiF[j] - hiF[i]:.0f} dB"))
            riser_bar[i:j + 1] = 1
            riser_prog[i:j + 1] = np.linspace(1.0 / (j - i + 1), 1.0, j - i + 1)
        i = j + 1
    # the one-shots cut from the stems, with their real lengths; a stem-detected riser ends at the next section/drop
    fill = np.zeros(n)
    imp = np.zeros(n)
    voc = np.zeros(n)
    for c in co:
        t, ty, L = float(c["t"]), c["type"], float(c.get("len") or 1.0)
        if ty == "riser":
            end = next((x for x in sec_starts + [float(bar_t[d]) for d in drops] if t + 0.5 < x <= t + 16.0), t + L)
            if any(sp[2] == "riser" and sp[0] - 0.5 <= t <= sp[1] for sp in spans):
                continue
            spans.append((t, end, "riser", f"{end - t:.1f} s, from the stem one-shots"))
            b0, b1 = bar_of(t), bar_of(end - 1e-3)
            riser_bar[b0:b1 + 1] = 1
            riser_prog[b0:b1 + 1] = np.linspace(1.0 / (b1 - b0 + 1), 1.0, b1 - b0 + 1)
        elif ty in ("fill", "impact", "shout"):
            nm = {"shout": "vocal shout"}.get(ty, ty)
            if any(sp[2] == nm and abs(sp[0] - t) < 1.0 for sp in spans):
                continue
            spans.append((t, t + L, nm, f"{L:.1f} s"))
            {"fill": fill, "impact": imp, "shout": voc}[ty][bar_of(t)] = 1
    # stems leaving: drums / bass / melody out, as runs with lengths (raw bars, so a 1-bar drop-out counts)
    outs = {}
    for nm, col in (("drums out", 0), ("bass out", 1), ("melody out", 2)):
        arr = np.zeros(n)
        for a, b in _runs(~on[:, col]):
            if a >= first and b <= last and a > 0:
                spans.append((float(B[a, 0]), float(B[b - 1, 1]), nm, f"{b - a} bar{'s' if b - a > 1 else ''}"))
                arr[a:b] = np.arange(1, b - a + 1)
        outs[nm] = arr
    # hooks: the phrase the song keeps coming back to, by repetition of what MERT hears + the melody stem's shape,
    # loud enough and with the melody stem on (so a buried vocal/lead counts as long as it repeats)
    M = _mert_bars(key, B)
    X = _z(BM) if M is None else np.concatenate([_z(M), 0.7 * _z(BM)], 1)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-6)
    W = np.concatenate([X[:-1], X[1:]], 1) / np.sqrt(2)              # 2-bar windows
    S = W @ W.T
    ok = other[:-1] & other[1:] & (np.convolve(rank, [0.5, 0.5], "valid") >= 0.35)
    idx = np.where(ok)[0]
    hooks, hook_bar, hook_occ = [], np.zeros(n), np.zeros(n)
    if len(idx) >= 6:
        far = np.abs(idx[:, None] - idx[None, :]) >= 4
        tau = max(0.55, float(np.percentile(S[np.ix_(idx, idx)][far], 93)))
        used = np.zeros(n - 1, bool)
        for motif in "AB":
            best, occ = None, []
            for i_ in idx:
                if used[i_]:
                    continue
                js = [j for j in idx if abs(j - i_) >= 4 and not used[j] and S[i_, j] >= tau]
                sc = len(js) * (0.5 + rank[i_:i_ + 2].mean())
                if len(js) >= 2 and (best is None or sc > best[0]):
                    best = (sc, i_, js)
            if best is None:
                break
            cand = sorted([best[1]] + best[2])
            for j in cand:                                            # non-overlapping occurrences
                if not occ or j - occ[-1] >= 2:
                    occ.append(j)
            if len(occ) < 3:
                break
            L = 2                                                     # grow to 4 bars when the next 2 repeat too
            if all(j + 3 < n - 1 for j in occ) and np.mean([S[occ[0] + 2, j + 2] >= tau * 0.95 for j in occ[1:]]) >= 0.6:
                L = 4
            # back-to-back occurrences are one stretch of the phrase looping: one span, "x k"
            groups = []
            for j in occ:
                if groups and j - (groups[-1][-1] + L) <= 1:
                    groups[-1].append(j)
                else:
                    groups.append([j])
            if len(groups) < 2:                                       # a hook comes BACK; one looping stretch isn't one
                used[occ[0]:min(n - 1, occ[-1] + L)] = True
                continue
            for k, g in enumerate(groups):
                j, j1 = g[0], min(n, g[-1] + L)
                hooks.append((float(B[j, 0]), float(B[j1 - 1, 1]), motif, k + 1, len(groups), len(g)))
                hook_bar[j:j1] = 1 if motif == "A" else 0.5
                hook_occ[j:j1] = (k + 1) / len(groups)
                used[max(0, j - 1):min(n - 1, j1)] = True
    # each bar: the most similar earlier bar (a loop / repeat partner)
    Sb = X @ X.T
    rep_sim, rep_of = np.zeros(n), np.full(n, -1)
    for i_ in range(n):
        if i_ >= 4:
            j = int(np.argmax(Sb[i_, :i_ - 3]))
            rep_sim[i_], rep_of[i_] = Sb[i_, j], j
    # bridges / turnarounds: 1-2 bars unlike both the bar before and the bar after, at (or within a bar of) a
    # section change or a lasting stem change - the short connecting pieces a song uses between parts
    bridge = np.zeros(n)
    nb_d = np.r_[1 - np.einsum("ij,ij->i", X[1:], X[:-1]), 0.0]     # distance bar i -> i+1
    thr = np.percentile(nb_d[:-1], 88) if n > 8 else 9
    sec_b = {k for k in range(1, n) if lab[k] != lab[k - 1]} | {k for k in range(1, n) if on[k, 0] != on[k - 1, 0]}
    k = 1
    while k < n - 2:
        for L in (1, 2):
            if k + L >= n:
                continue
            into, out_ = nb_d[k - 1], nb_d[k + L - 1]                 # entering and leaving the piece
            inside = 1 - (X[k] @ X[k + L - 1]) if L == 2 else 0.0
            near = any(abs(k - b_) <= 1 or abs(k + L - b_) <= 1 for b_ in sec_b)
            if into >= thr and out_ >= thr and inside < thr and near and first <= k < last and not bridge[max(0, k - 3):k].any():
                spans.append((float(B[k, 0]), float(B[k + L - 1, 1]), "bridge", f"{L} bar{'s' if L > 1 else ''}"))
                bridge[k:k + L] = 1
                k += L
                break
        else:
            k += 1
            continue
    # per-bar features + verbose account
    secn = ("intro", "chill", "groove", "build", "peak", "breakdown", "outro")
    sec_of = np.zeros(n, int)
    pos = np.zeros(n)
    left = np.zeros(n)
    k0 = 0
    for s0, s1, labl, nb in secs:
        for q in range(nb):
            if k0 + q < n:
                sec_of[k0 + q], pos[k0 + q], left[k0 + q] = secn.index(labl) if labl in secn else 2, (q + 1) / nb, nb - q - 1
        k0 += nb
    loud = np.percentile(F[:, :3], 90, axis=0)
    rel = F[:, :3] - loud                                             # dB vs the stem's own loud level
    busy = F[:, 5:8] / (np.percentile(F[:, 5:8], 90, axis=0) + 1e-6)
    lev_tr = np.r_[0.0, np.diff(rank)]
    br_tr = np.r_[0.0, np.diff(br)]
    drop_here = np.zeros(n)
    drop_here[[d for d in drops if d < n]] = 1
    nxt_drop = np.array([min([d - i_ for d in drops if d > i_] or [99]) for i_ in range(n)], float)
    feat = np.zeros((n, len(FEAT_NAMES)), np.float32)
    feat[np.arange(n), sec_of] = 1
    feat[:, 7:] = np.stack([pos, np.minimum(left, 32) / 32, (np.arange(n) - first) % 4 / 3.0, (np.arange(n) - first) % 8 / 7.0,
                            np.clip(rel[:, 0] / 30 + 1, 0, 1), np.clip(rel[:, 1] / 30 + 1, 0, 1), np.clip(rel[:, 2] / 30 + 1, 0, 1),
                            on[:, 0], on[:, 1], on[:, 2], rank, lev_tr, br, br_tr * 10, np.clip(busy[:, 0], 0, 2),
                            np.clip(busy[:, 1], 0, 2), np.clip(busy[:, 2], 0, 2), np.clip((hiF - hiF.max()) / 30 + 1, 0, 1),
                            riser_bar, riser_prog, fill, imp, voc, hook_bar, hook_occ, drop_here, (nxt_drop == 1).astype(float),
                            np.minimum(nxt_drop, 16) / 16, rep_sim, np.minimum(outs["drums out"], 8) / 8,
                            np.minimum(outs["bass out"], 8) / 8, np.minimum(outs["melody out"], 8) / 8, bridge], 1)
    fmt = lambda t: f"{int(t // 60)}:{int(t % 60):02d}"
    word = lambda v: "full" if v > -4 else "present" if v > -10 else "faint" if v > -ON_DB else "out"
    desc = []
    for i_ in range(n):
        lb = secn[sec_of[i_]]
        sec_len = next(s[3] for s in secs if s[0] <= B[i_, 0] + 1e-3 < s[1] + 1e-3) if any(s[0] <= B[i_, 0] + 1e-3 < s[1] + 1e-3 for s in secs) else 1
        bits = [f"{lb.capitalize()}, bar {sec_len - int(left[i_])} of {sec_len}", f"phrase bar {(i_ - first) % 4 + 1}/4"]
        bits.append("drums " + word(rel[i_, 0]) + ("" if not on[i_, 0] or busy[i_, 0] < 1.2 else ", busy"))
        bits.append("bass " + word(rel[i_, 1]))
        bits.append("melody/vocals " + word(rel[i_, 2]))
        tr = "rising" if lev_tr[i_] > 0.08 else "falling" if lev_tr[i_] < -0.08 else "steady"
        bits.append(f"level {rank[i_]:.2f} ({tr})" + (", getting brighter" if br_tr[i_] > 0.01 else ", getting darker" if br_tr[i_] < -0.01 else ""))
        if riser_bar[i_]:
            bits.append(f"riser building ({riser_prog[i_] * 100:.0f}% through)")
        for nm in ("drums out", "bass out", "melody out"):
            if outs[nm][i_]:
                tot = int(outs[nm][i_])
                j = i_
                while j + 1 < n and outs[nm][j + 1] == outs[nm][j] + 1:
                    j += 1
                bits.append(f"{nm} (bar {tot} of {int(outs[nm][j])})")
        h = next((h for h in hooks if h[0] <= B[i_, 0] + 1e-3 < h[1]), None)
        if h:
            bits.append(f"hook {h[2]} playing (time {h[3]} of {h[4]}" + (f", looped x{h[5]})" if h[5] > 1 else ")"))
        if bridge[i_]:
            bits.append("bridge / turnaround bar")
        if drop_here[i_]:
            bits.append("DROP lands here")
        elif nxt_drop[i_] <= 4:
            bits.append(f"drop in {int(nxt_drop[i_])} bar{'s' if nxt_drop[i_] > 1 else ''}")
        if fill[i_]:
            bits.append("drum fill")
        if imp[i_]:
            bits.append("impact hit")
        if voc[i_]:
            bits.append("vocal shout")
        if rep_sim[i_] >= 0.85 and rep_of[i_] >= 0:
            bits.append(f"repeats {fmt(B[rep_of[i_], 0])}")
        desc.append("; ".join(bits))
    spans.sort()
    return {"spans": [(round(a, 2), round(b, 2), c, d) for a, b, c, d in spans], "hooks": hooks, "desc": desc,
            "feat": feat.round(3).tolist(), "feat_names": list(FEAT_NAMES)}


def run(keys=None):
    from . import gpu_routes as GR
    S = GR.struct()
    keys = keys or [k for k in S if os.path.exists(os.path.join(MEL_DIR, k + ".npy"))]
    out = {}
    for n_, k in enumerate(keys):
        try:
            r = label(k, S[k])
        except Exception as e:                                        # one bad song must not stop the library
            print("skip", k, e, flush=True)
            continue
        if r is not None:
            out[k] = r
        if n_ % 100 == 0 and len(keys) > 1:
            print(f"{n_}/{len(keys)}", flush=True)
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from .gpu import job
    a = sys.argv[1:]
    with job("song events", need_mb=800):
        if a and a[0] == "keys":
            R = run(a[1:])
            json.dump(R, open(REVIEW, "w", encoding="utf-8"))
            for k, r in R.items():
                print(k, [(round(s[0]), s[2], s[3]) for s in r["sections"]])
                print("  moves:", [(round(m["t"]), m["from"] + "->" + m["to"], m["did"]) for m in r["moves"]][:12])
        else:
            R = run()
            pickle.dump(R, open(OUT, "wb"))
            from collections import Counter
            print(len(R), "songs;", Counter(s[2] for r in R.values() for s in r["sections"]))
