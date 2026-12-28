"""The better splitter: the thin-bass check, which songs still need a go, and when the redo of older songs runs."""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from conductor import addlist, splitter


def _noise(seconds, level, seed=0):
    return (np.random.default_rng(seed).standard_normal((int(seconds * splitter.SR), 2)) * level).astype(np.float32)


def test_thin():
    old = _noise(40, 0.1)
    assert not splitter.thin(old, old)
    assert not splitter.thin(old, old * 0.5)                # 6 dB down is no hollow song
    gone = old.copy()
    gone[: 8 * splitter.SR] *= 0.1                          # 20 dB down for a fifth of it
    assert splitter.thin(old, gone)
    gone = old.copy()
    gone[: 3 * splitter.SR] *= 0.1                          # a short part is fine
    assert not splitter.thin(old, gone)


def test_better_marks_last(tmp_path, monkeypatch):
    import soundfile as sf
    monkeypatch.setattr(splitter, "STEMS", str(tmp_path))
    song, y = str(tmp_path / "a.wav"), _noise(12, 0.1)
    sf.write(song, y, splitter.SR, subtype="FLOAT")

    class Fake:
        def split(self, y):
            return np.stack([y * 0.5, y * self.bass])
    f, seen = Fake(), []
    f.bass = 0.5
    assert splitter.better(f, "k", song, y, lambda k: seen.append(splitter.settled(k)))
    assert seen == [False] and splitter.settled("k")
    r, _ = sf.read(str(tmp_path / "k_rhythm.flac"))
    d, _ = sf.read(str(tmp_path / "k_drums.flac"))
    assert len(r) == len(y) and np.abs(r - y).max() < 1e-3 and np.abs(d - y / 2).max() < 1e-3
    f.bass = -0.49                                          # nearly nothing left of drums + bass
    assert not splitter.better(f, "t", song, y)
    assert splitter.settled("t") and not os.path.exists(str(tmp_path / "t_rhythm.flac"))


def test_pending(tmp_path, monkeypatch):
    from conductor.analysis import cache_key
    st, mu = tmp_path / "stems", tmp_path / "music"
    st.mkdir(), mu.mkdir()
    monkeypatch.setattr(splitter, "STEMS", str(st))
    for n in "abc":
        (mu / f"{n}.mp3").write_bytes(n.encode() * 9)
    ks = {n: cache_key(str(mu / f"{n}.mp3")) for n in "abc"}
    for n in "ab":                                          # c was never processed
        for e in ("_rhythm.flac", "_drums.flac", "_callouts.json"):
            (st / (ks[n] + e)).write_text("x")
    splitter.mark(ks["b"], "thin")
    assert [k for k, _ in splitter.pending([str(mu), str(mu), str(tmp_path / "gone")])] == [ks["a"]]


def test_redo_tick(monkeypatch):
    calls, alive = [], {"v": True}
    monkeypatch.setattr(addlist, "start", lambda u: calls.append(u) or True)
    monkeypatch.setattr(addlist, "_stop_redo", lambda: calls.append("stop") or True)
    monkeypatch.setattr(addlist, "_job_alive", lambda p: alive["v"])
    monkeypatch.setattr(splitter, "pending", lambda f: [("k", "p")])
    addlist._redo.update(t=-1e9, job=None, tried=False, busy=False, n=None)
    now = [0.0]

    def go(on, mission, n=3):
        for _ in range(n):
            now[0] += 6
            addlist.redo_tick(on, mission, "Mine", now[0])
            for _ in range(200):
                if not addlist._redo["busy"]:
                    break
                time.sleep(0.01)
    go(False, False)
    go(True, True)
    assert calls == []                                      # off, or in a mission: nothing
    go(True, False)
    assert calls == ["redo:Mine"]                           # once
    go(True, True)
    assert calls == ["redo:Mine", "stop"]                   # a mission ends it
    go(True, False)
    assert calls[2:] == ["redo:Mine"]                       # and it carries on afterwards
    alive["v"] = False
    go(True, False)
    assert len(calls) == 3                                  # it ended on its own: not again
    go(False, False)
    alive["v"] = True
    go(True, False)
    assert calls[3:] == ["redo:Mine"]                       # switched off and on again
    go(False, False)
    assert calls[4:] == ["stop"]


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
