"""2026-12-21: a player that keeps time but mixes no sound. A training replay or a scoreboard render without audio only
needs to know what was playing, where in it and how loud each part was set; mixing the audio on the processor and
throwing it away was a large part of its time. mute(player) swaps LocalPlayer._block for one that moves every state on
exactly as the real one does (same arithmetic, same order), without touching a sample. The live app never uses this.

If _Deck.render, _render, _block, _mix_oneshots or _mix_accents change in players.py, change this too:
cache/nn/test_dry1221.py runs both side by side and compares every state after every block."""
from __future__ import annotations

import numpy as np

from .players import LocalPlayer, _Deck

_NOTHING = np.zeros((0, 2), np.float32)


def _last_eased(d: _Deck, name: str, frames: int):
    """_Deck._eased, its last value only."""
    e = getattr(d, "_ease_" + name, None)
    if e is None:
        return None
    a, b, n, k = e
    x = np.clip((k + np.array([frames], np.float32)) / max(1.0, n), 0, 1)
    v = a + (b - a) * (x * x * (3 - 2 * x))
    k += frames
    setattr(d, "_ease_" + name, None if k >= n else (a, b, n, k))
    return float(v.astype(np.float32)[-1])


def _level(d: _Deck, name: str, tgt: float, per: float, frames: int) -> None:
    now = getattr(d, name)
    if now != tgt or now < 1.0:
        new = _last_eased(d, name, frames)
        if new is None:
            step = frames / max(1.0, per)
            new = min(tgt, now + step) if tgt > now else max(tgt, now - step)
        setattr(d, name, new)


def advance(d: _Deck, frames: int) -> None:
    """_Deck.render without the sound."""
    d.pos += frames
    if d.tail:
        k = np.clip(d.tail_k + np.array([frames], np.float32) / (0.02 * 44100), 0, 1)
        d.tail_k = float(k[-1])
    if d.built and d.pos >= getattr(d, "built_end", 1 << 62):
        d.built = False
    if d.rhythm is not None and not d.built:
        _level(d, "layer", getattr(d, "layer_target", 1.0), getattr(d, "layer_frames", 44100.0), frames)
        _level(d, "mel", d.mel_target, d.mel_frames, frames)
    if d.drums is not None and not d.built:
        _level(d, "dr", getattr(d, "dr_target", 1.0), getattr(d, "dr_frames", 2205.0), frames)
    direction = 1.0 if d.target > d.gain else -1.0
    ramp = d.gain + direction * d.step * np.array([frames], np.float32)
    d.gain = float(np.clip(ramp, min(d.gain, d.target), max(d.gain, d.target))[-1])


def _render(pl: LocalPlayer, frames: int) -> None:
    done = 0
    while done < frames:
        n = frames - done
        cur = pl._current
        if pl._pending is not None:
            cue, data, trig, pre = pl._pending
            if cur is None or cur.pos >= trig or cur.pos >= len(cur.data):
                pl._pending = None
                pl._start_now(cue, data, pre)
                continue
            n = min(n, trig - cur.pos)
        if cur is not None and cur.loop is not None and cur.target > 0:
            until = cur.loop[1] - cur.loop_xf - cur.pos
            if until <= 0:
                pl._spawn_loop(cur)
                continue
            n = min(n, until)
        for d in pl._decks:
            advance(d, n)
        done += n
    pl._decks = [d for d in pl._decks if not d.finished or d is pl._current]


def _eased_to(now: float, tgt: float, step: float) -> float:
    return min(tgt, now + step) if tgt > now else max(tgt, now - step)


def block(pl: LocalPlayer, frames: int) -> np.ndarray:
    """LocalPlayer._block without the sound (lock held)."""
    pl._run_levels(frames)
    pl._lane_block(frames)
    _render(pl, frames)
    # _mix_oneshots
    duck, left = getattr(pl, "_duck", 1.0), getattr(pl, "_duck_frames_left", 0)
    target = getattr(pl, "_duck_target", 1.0) if left > 0 else 1.0
    rate = frames / (0.05 * pl.SR) if target < duck else frames / (0.9 * pl.SR)
    pl._duck = max(target, duck - rate) if target < duck else min(target, duck + rate)
    if left > 0:
        pl._duck_frames_left = left - frames
    shots = getattr(pl, "_oneshots", None)
    if shots:
        for sh in shots:
            sh[1] += frames
        pl._oneshots = [sh for sh in shots if sh[1] < len(sh[0])]
    # _mix_accents
    acc = getattr(pl, "_accents", None)
    if acc:
        fade = int(0.06 * pl.SR)
        pl._accents = [a for a in acc if pl._frames + frames < min(a[1] + len(a[0]), a[3] + fade)]
    if hasattr(pl, "_tone_ba"):
        pl.tone = _eased_to(pl.tone, getattr(pl, "tone_target", 0.0), frames / (getattr(pl, "tone_time", 1.0) * pl.SR))
    if hasattr(pl, "_scoop_ba"):
        pl.scoop = _eased_to(pl.scoop, getattr(pl, "scoop_target", 0.0), frames / (getattr(pl, "scoop_time", 1.0) * pl.SR))
    pl.trim = _eased_to(pl.trim, pl.trim_target, frames / (pl.trim_time * pl.SR))
    pl._frames += frames
    return _NOTHING


def mute(pl: LocalPlayer) -> LocalPlayer:
    pl._block = lambda frames: block(pl, frames)
    return pl
