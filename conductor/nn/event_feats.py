"""Song event map -> per-tick Conductor-net inputs (2026-12-11).

For every tick of a candidate timeline: which song is playing at what song time, which bar of it that is, and what
the song is doing there (section, phrase position, riser / fill / hook / bridge, how far to the next drop, which stems
are playing) - so the net knows how the song moves within itself and which parts it has to remix with.

Built from cache/nn/song_events.pkl (conductor.nn.song_events all). Batched on the GPU: one searchsorted over every
bar of the library. Songs with no event map give zeros (has_ev stays 1: the net knows the map is simply empty there).
"""
from __future__ import annotations

import os
import pickle

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PKL = os.path.join(HERE, "cache", "nn", "song_events.pkl")
USE = ["sec_intro", "sec_chill", "sec_groove", "sec_build", "sec_peak", "sec_breakdown", "sec_outro",
       "sec_pos", "sec_bars_left", "phrase_pos4", "phrase_pos8", "drums_on", "bass_on", "other_on", "level",
       "riser_progress", "fill", "impact", "hook", "drop_next_bar", "bars_to_drop", "bridge",
       "drums_out_run", "melody_out_run"]
# 2026-12-11 user: "it needs to know what is and isn't an intense song so it can pick the right one - like the state
# machine". The state machine's own section labels (gpu_routes.struct: Song Map role / states.role_of tier + energy),
# per bar. Appended after the pass-9 columns so pass-9 nets read the first 27 and stay unchanged.
TIERS = ["explore", "bridge", "build", "skirmish", "horde", "peak"]
INT = ["int_" + t for t in TIERS] + ["int_level", "sec_energy"]
NAMES = USE + ["bar_phase", "in_map", "has_ev"] + INT
NEV = len(NAMES)
NEV9 = len(USE) + 3                       # the pass-9 width
_BANK = None
_ST = None


def _intensity(key, bars):
    """(n bars, len(INT)) in 0..1: the state machine's tier of the section each bar starts in, its level, its energy."""
    out = np.zeros((len(bars), len(INT)), np.float32)
    st = (_ST or {}).get(key)
    if not st:
        return out
    for i, b0 in enumerate(bars[:, 0]):
        sec = next((x for x in st["sec"] if x[0] <= b0 + 0.05 < x[1]), None)
        if sec is None:
            continue
        if sec[2] not in TIERS:                                 # "skip": the user banned it
            continue
        r = sec[2]
        out[i, TIERS.index(r)] = 1.0
        out[i, len(TIERS)] = {"explore": 0, "bridge": 0, "build": 1, "skirmish": 2, "horde": 3, "peak": 4}[r] / 4.0
        out[i, len(TIERS) + 1] = float(np.clip(sec[3], 0, 1))
    return out


def bank():
    """(key -> song index, global bar starts (float64, song*1e5 + s), bar song, bar end, bar features uint8) on the live device."""
    global _BANK
    from .gpu import device, same
    dev = device()
    if _BANK is None or not same(_BANK[1].device, dev):     # ("cuda" vs a tensor's "cuda:0" is the same card)
        import torch
        ev = pickle.load(open(PKL, "rb")) if os.path.exists(PKL) else {}
        idx, gs, gb, ge, fb, fi = {}, [], [], [], [], []
        from . import gpu_routes as GR
        global _ST
        _ST = GR.struct()
        for k, v in ev.items():
            bars, feat, nm = v.get("bars") or [], v.get("feat") or [], v.get("feat_names") or []
            if not bars or len(bars) != len(feat):
                continue
            cols = [nm.index(c) for c in USE]
            s = len(idx)
            idx[k] = s
            b = np.array(bars, np.float64)
            gs.append(np.full(len(b), s))
            gb.append(s * 1e5 + b[:, 0])
            ge.append(b[:, 1])
            fb.append(np.clip(np.array(feat, np.float32)[:, cols], 0, 1))
            fi.append(_intensity(k, b))
        cat = lambda a, d: np.concatenate(a) if a else np.zeros(0, d)
        F = (np.concatenate(fb) if fb else np.zeros((0, len(USE)), np.float32))
        FI = (np.concatenate(fi) if fi else np.zeros((0, len(INT)), np.float32))
        _BANK = (idx, torch.tensor(cat(gb, np.float64), device=dev), torch.tensor(cat(gs, np.int64), device=dev),
                 torch.tensor(cat(ge, np.float64), device=dev),
                 torch.tensor(np.concatenate([F, np.zeros((1, len(USE)), np.float32)]) * 255, device=dev).round().to(torch.uint8),
                 torch.tensor(np.concatenate([FI, np.zeros((1, len(INT)), np.float32)]) * 255, device=dev).round().to(torch.uint8))
    return _BANK


def ticks(cands, T: int, tick: float = 0.4, ncol: int | None = None):
    """cands: list of segment lists (gpu_render timelines). -> (B, T, n or NEV) uint8 (x255) on the live device.
    ncol = NEV9 gives a pass-9 net exactly the columns it was trained on."""
    import torch
    idx, gb, gs, ge, F, FI = bank()
    B, S = len(cands), max(1, max(len(c) for c in cands))
    num = np.zeros((B, S, 5), np.float64)               # song (-1 none), at, t0, t1, rate
    num[..., 0] = -1
    num[..., 3] = -1e9
    for b, c in enumerate(cands):
        for si, s in enumerate(c):
            num[b, si] = (idx.get(s["key"], -1), s["at"], s["t0"], s["t1"], s.get("rate", 1.0))
    dev = gb.device
    n = torch.from_numpy(num).to(dev)
    sg, at, t0, t1, rate = [n[..., i:i + 1] for i in range(5)]            # (B, S, 1)
    tc = (torch.arange(T, device=dev, dtype=torch.float64) + 0.5) * tick  # tick centres (clip s)
    act = (tc >= t0) & (tc < t1)                                            # (B, S, T)
    w = act * torch.arange(1, S + 1, device=dev)[None, :, None]
    last = w.argmax(1)                                                      # (B, T): the latest segment that plays
    any_ = act.any(1)
    pick = lambda x: x.expand(-1, -1, T).gather(1, last[:, None]).squeeze(1)
    song, st = pick(sg), pick(at + (tc - t0) * rate)                        # (B, T)
    out = torch.zeros(B, T, NEV, dtype=torch.uint8, device=dev)
    out[..., NEV9 - 1] = 255                                              # has_ev
    ok = any_ & (song >= 0)
    if len(gb):
        g = song.clamp_min(0) * 1e5 + st
        bi = (torch.searchsorted(gb, g.reshape(-1), right=True) - 1).view(B, T)
        bc = bi.clamp_min(0)
        ok = ok & (bi >= 0) & (gs[bc] == song.long()) & (st < ge[bc])
        bs = gb[bc] - song.clamp_min(0) * 1e5
        ph = ((st - bs) / (ge[bc] - bs).clamp_min(1e-3)).clamp(0, 1)
        out[..., :len(USE)] = F[torch.where(ok, bc, torch.full_like(bc, len(F) - 1))]
        out[..., len(USE)] = (ph * 255 * ok).round().to(torch.uint8)
        out[..., NEV9:] = FI[torch.where(ok, bc, torch.full_like(bc, len(FI) - 1))]
    out[..., len(USE) + 1] = ok.to(torch.uint8) * 255
    return out if ncol is None else out[..., :ncol]
