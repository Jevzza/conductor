"""2026-12-22: the player shares the blend builder's drums / bass copies and only a few songs stay decoded."""
import glob, os, types
import numpy as np, pytest, soundfile as sf
from conductor import routes, players
from conductor.analysis import cache_key

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _songs(n):
    import json
    out = []
    for p in json.load(open(os.path.join(HERE, "cache", "levels.json"), encoding="utf-8")):
        if os.path.exists(p) and os.path.getsize(p) < 12e6 and all(os.path.exists(os.path.join(HERE, "cache", "stems", cache_key(p) + f"_{k}.flac")) for k in ("rhythm", "drums")):
            out.append(types.SimpleNamespace(path=p))
            if len(out) == n:
                return out
    pytest.skip("not enough songs here")


def test_same_sound_one_copy_and_bounded():
    pl = players.LocalPlayer(stream=False, log=False)
    S = _songs(6)
    for i, t in enumerate(S):
        pl._decode(t.path)
        for kind, f in (("rhythm", pl._rhythm_for), ("drums", pl._drums_for)):
            y = f(t)
            assert y is routes._stem(t, kind)                                      # one copy, not two
            if i < 2:                                                             # the sound the player's own copy had
                own = sf.read(os.path.join(HERE, "cache", "stems", cache_key(t.path) + f"_{kind}.flac"), dtype="float32", always_2d=True)[0]
                own *= routes._GAIN[t.path]
                assert y.dtype == np.float32 and np.array_equal(y, own)
        pl._decks = [types.SimpleNamespace(track=S[0])]                            # the first song goes on sounding
        pl._trim_cache(t)
        assert "rhythm:" + S[0].path in pl._cache and "drums:" + S[0].path in pl._cache
        assert "rhythm:" + t.path in pl._cache and "drums:" + t.path in pl._cache
        assert len(pl._cache) <= 2 * routes.KEEP
    assert len(routes._AUDIO) <= routes.KEEP and len(routes._STEM) <= 2 * routes.KEEP
    held = {id(a): a.nbytes for a in [*routes._AUDIO.values(), *routes._STEM.values(), *pl._cache.values()] if a is not None}
    print("held", sum(held.values()) >> 20, "MB in", len(held))
    assert len(held) <= 3 * routes.KEEP + 2                                        # + the song still sounding
