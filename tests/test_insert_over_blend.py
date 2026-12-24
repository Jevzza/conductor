"""CONDUCTOR_INSERT_OVER_BLEND: an insert over a running blend is cut from the song, not from the blend's audio."""
import hashlib
import os

import numpy as np
import soundfile as sf

from conductor import accents, reflex, vocals
from conductor.nn import preflight as PF, state_in as SI

SR = 44100
NAME = "insert 1 bar hot -> @50.00s intense"


class Tr:
    path = ""
    title = "song"
    beats = [i * 0.5 for i in range(400)]
    downbeats = [i * 2.0 for i in range(100)]

    def _period(self):
        return 0.5


class Pl:
    SR = SR

    def __init__(self, clean, deck_data, built, switch):
        self.clean, self.deck_data, self.built, self.switch = clean, deck_data, built, switch
        self.shots = []
        self.tr = Tr()

    def clock(self):
        return {"f": 100000, "pos": 20.0, "left": 60.0, "track": self.tr, "built": self.built, "data": self.deck_data,
                "drums": None, "rhythm": None, "deck": 1, "loop": None, "stems": True, "switches": 0, "switch": self.switch}

    def _decode(self, path):
        return self.clean

    def accent(self, shots=(), pts=(), cut=False):
        self.shots.append((list(shots), list(pts), cut))


def rig(tmp_path, monkeypatch, built=True, switch=None, flag="1", sung=0.0):
    monkeypatch.setenv("CONDUCTOR_INSERT_OVER_BLEND", flag)
    monkeypatch.setattr(accents, "OUT", str(tmp_path / "acc"))
    song = tmp_path / "song.mp3"
    song.write_bytes(b"x")
    rng = np.random.default_rng(1)
    clean = (rng.standard_normal((SR * 70, 2)) * 0.1).astype(np.float32)
    deck = clean.copy()
    if built:                                   # the deck holds the blend (a sentinel level) over 40-60 s, where the piece lies
        deck[40 * SR:60 * SR] = 0.9
    pl = Pl(clean, deck, built, switch)
    pl.tr.path = str(song)
    monkeypatch.setattr(vocals, "frac", lambda *a, **k: sung)
    r = reflex.Reflex(pl)
    r.bank_for = pl.tr.path
    return r, pl, clean, deck


def test_flag_off_refuses_over_a_blend(tmp_path, monkeypatch):
    for built, sw in ((True, None), (False, 3.0)):
        r, pl, *_ = rig(tmp_path, monkeypatch, built=built, switch=sw, flag="0")
        assert r.play_net(NAME, 1.0) is None and pl.shots == []


def test_insert_over_built_blend_uses_song_audio_and_leaves_blend_alone(tmp_path, monkeypatch):
    r, pl, clean, deck = rig(tmp_path, monkeypatch)
    before = hashlib.sha1(deck.tobytes()).hexdigest()
    out = r.play_net(NAME, 1.0)
    assert out is not None
    (shots, pts, cut), = pl.shots
    wav, at, skip, gain = shots[0]
    y, sr = sf.read(wav, dtype="float32", always_2d=True)
    a = int(49.5 * SR)
    mid = slice(SR // 2, len(y) - SR // 2)                       # between the fades
    assert np.allclose(y[mid], clean[a:a + len(y)][mid], atol=1e-6)      # the song at 49.5 s ...
    assert not np.isclose(np.abs(y[mid]).max(), 0.9)                     # ... not the blend's sentinel
    assert hashlib.sha1(deck.tobytes()).hexdigest() == before            # the blend's buffer is untouched
    a0 = shots[0][1]
    assert pts[-1][1] == reflex.OPEN and pts[-1][0] > a0                 # it hands the music back after the insert


def test_insert_over_waiting_switch_uses_outgoing_song(tmp_path, monkeypatch):
    r, pl, clean, deck = rig(tmp_path, monkeypatch, built=False, switch=6.0)
    assert r.play_net(NAME, 1.0) is not None
    y, _ = sf.read(pl.shots[0][0][0][0], dtype="float32", always_2d=True)
    assert np.allclose(y[SR // 2:-SR // 2], clean[int(49.5 * SR):int(49.5 * SR) + len(y)][SR // 2:-SR // 2], atol=1e-6)


def test_no_second_vocal_over_a_blend(tmp_path, monkeypatch):
    r, pl, *_ = rig(tmp_path, monkeypatch, sung=0.4)
    assert r.play_net(NAME, 1.0) is None and pl.shots == []
    r, pl, *_ = rig(tmp_path, monkeypatch, sung=0.0)
    assert r.play_net(NAME, 1.0) is not None


def test_plain_insert_unchanged_off_and_on(tmp_path, monkeypatch):
    outs = []
    for flag in ("0", "1"):
        r, pl, *_ = rig(tmp_path, monkeypatch, built=False, switch=None, flag=flag, sung=0.9)   # even a sung piece: the old path
        assert r.play_net(NAME, 1.0) is not None
        (shots, pts, cut), = pl.shots
        outs.append((os.path.basename(shots[0][0]).split('_', 1)[1], shots[0][1:], pts, cut))
    assert outs[0] == outs[1]


def run(blend=True, ins=False):
    runs = []
    if blend:
        runs.append(("blend", 8.0, 14.0))
    if ins:
        runs.append(("insert", 9.0, 12.0))
    return {"runs": runs}


def test_playable_busy_rule(monkeypatch):
    c = ("insert 1 bar hot -> @50s x", [], None, None, 0, None, "insert")
    monkeypatch.delenv("CONDUCTOR_INSERT_OVER_BLEND", raising=False)
    assert not SI.playable_busy(c, True, run())
    monkeypatch.setenv("CONDUCTOR_INSERT_OVER_BLEND", "1")
    assert SI.playable_busy(c, True, run())
    assert not SI.playable_busy(c, True, run(blend=False))              # only over a blend
    assert not SI.playable_busy(c, True, run(ins=True))                 # not over an insert of its own
    assert not SI.playable_busy(c, False, run())                        # a net without tiers has no inserts
    assert not SI.playable_busy(c, True)                                # no state: as before
    assert not SI.playable_busy(c, True, {"runs": [("blend", 1.0, 9.0)]})   # the blend is over at the decision tick


def test_sidecar_carries_and_needs_flag():
    env = {"CONDUCTOR_INSERT_OVER_BLEND": "1", "CONDUCTOR_STATE_IN": "1", "CONDUCTOR_TIERS": "1"}
    assert PF.sidecar_of(env)["CONDUCTOR_INSERT_OVER_BLEND"] == "1"
    assert not [b for b in PF.check(PF.sidecar_of(env), env) if "INSERT_OVER_BLEND" in b]
    bad = PF.check(PF.sidecar_of(dict(env, CONDUCTOR_STATE_IN="0")), dict(env, CONDUCTOR_STATE_IN="0"))
    assert any("INSERT_OVER_BLEND" in b and "STATE_IN" in b for b in bad)
    assert PF.check({"CONDUCTOR_INSERT_OVER_BLEND": "0"}, env)           # a file saying off against a run saying on


def test_hook_not_over_a_blend(tmp_path, monkeypatch):
    r, pl, *_ = rig(tmp_path, monkeypatch)
    assert r.play_net("layer hook @50.00s 2.00s", 1.0) is None and pl.shots == []


def test_sung_window_refused_in_training_and_live(tmp_path, monkeypatch):
    import json
    import random
    from conductor.nn import tiers as TI, conductor_net as CN, gpu_routes as GR
    # live: refused (see test_no_second_vocal_over_a_blend); training: the same window question gives a stays row
    r, pl, *_ = rig(tmp_path, monkeypatch, sung=0.4)
    assert r.play_net(NAME, 1.0) is None
    monkeypatch.setattr(vocals, "frac", lambda *a, **k: 0.4)
    monkeypatch.setattr(TI, "_sung", TI._sung)
    seen = []
    monkeypatch.setattr(vocals, "insert_sung", lambda tr, t, L: seen.append((t, L)) or True)
    monkeypatch.setattr(json, "load", json.load)
    monkeypatch.setenv("CONDUCTOR_INSERT_OVER_BLEND", "1")
    st = {"db": [i * 2.0 for i in range(60)], "beats": [i * 0.5 for i in range(240)], "sec": [(60.0, 80.0, "build")], "hooks": []}
    monkeypatch.setattr(GR, "struct", lambda: {"k": st})
    monkeypatch.setattr(GR, "landing", lambda *a, **k: 50.0)
    monkeypatch.setattr(GR, "fight_landing", lambda *a, **k: 50.0)
    monkeypatch.setattr(GR, "role_at", lambda *a, **k: "x")
    monkeypatch.setattr(TI, "pieces", lambda k: {})
    monkeypatch.setattr(TI, "stingers", lambda k: {})
    monkeypatch.setattr(TI, "_sung", lambda key, t, L: bool(vocals.insert_sung(None, t, L)))
    DEC = CN.DEC
    m = {"key": "k", "pdec": 10.0, "pre": [], "cur": {"key": "k", "t0": 0.0, "at": 0.0}, "runs": [("blend", DEC - 2, DEC + 4)]}
    rows = [c for c in TI.moves(m, random.Random(1)) if c[6] == "insert"]
    assert seen and rows and all(c[0].endswith("stays)") for c in rows)
    seen.clear()
    monkeypatch.setattr(vocals, "insert_sung", lambda tr, t, L: False)
    rows = [c for c in TI.moves(m, random.Random(1)) if c[6] == "insert"]
    assert any(not c[0].endswith("stays)") for c in rows)
    seen.clear()
    m2 = dict(m, runs=[])                                   # no blend: a sung piece is still offered, as before
    monkeypatch.setattr(vocals, "insert_sung", lambda tr, t, L: True)
    assert any(not c[0].endswith("stays)") for c in TI.moves(m2, random.Random(1)) if c[6] == "insert")


def test_a_hit_is_no_louder_than_the_music_under_it():
    """2026-12-23 user: 'when it layers over a blend, the volume increases quite substantially'."""
    import threading
    import numpy as np
    from conductor.players import LocalPlayer
    p = LocalPlayer(stream=False, log=False)
    n, SR = 2048, p.SR
    rng = np.random.default_rng(1)
    loud = rng.normal(0, 0.5, (SR, 2)).astype(np.float32)
    loud = np.concatenate([loud, np.repeat(loud, 5, 0) * 0.05])        # it rings on for 5 s: the strike counts, not the tail
    for level in (0.05, 0.2):
        p._music_ms, p._frames, p._accents = None, 0, []
        music = lambda: rng.normal(0, level, (n, 2)).astype(np.float32)
        for _ in range(60):
            p._mix_accents(n, music()); p._frames += n
        # the file itself is quiet, the pieces it is mixed from are not: those are what is heard
        p._accents = [[loud * 0.1, p._frames, False, 1 << 62, (loud, loud, loud), p._shot_level(loud), None]]
        top = 0.0
        for _ in range(20):
            m = music(); p._mix_accents(n, m); p._frames += n
            top = max(top, float(np.sqrt(np.mean(m ** 2))))
        assert 0.3 < 20 * np.log10(top / level) < 1.6
