"""StateLabel is the StateDirector's state machine: told what the director's music did (its busy / hold / blend timers),
it gives the director's label at every one of its ticks, on a recorded mission (skipped without the local recordings)."""
import contextlib
import glob
import io
import os

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECS = sorted(glob.glob(os.path.join(HERE, "recordings", "darktide_2026-12-01_*.jsonl")))


@pytest.mark.skipif(not RECS, reason="no local recordings")
def test_state_label_equals_the_state_director_label_on_a_recording():
    from conductor import moments as M, states, state_label as SL
    from conductor.profile import Profile
    from conductor.train_libs import _libs
    try:
        lib = next(iter(_libs().values()))[0]
    except Exception:
        pytest.skip("no local libraries")
    prof = Profile.load(os.path.join(HERE, "profiles", "darktide.json"))
    log, orig = [], states.StateDirector._tick

    def tick(self, intent, now, pos):
        timers = (self._busy_until, getattr(self, "_hold_until", 0.0), getattr(self, "_hold_strong_until", 0.0),
                  getattr(self, "_blend_from", -1e9), self.legacy.track is not None and pos is not None)
        c = orig(self, intent, now, pos)
        log.append((now, states.state_of(intent), timers, self.state))
        return c

    states.StateDirector._tick = tick
    try:
        span = M._missions(M._events(RECS[0]))[0]
        with contextlib.redirect_stdout(io.StringIO()):
            M.replay(RECS[0], span, lib, prof)
    finally:
        states.StateDirector._tick = orig
    L = SL.StateLabel()
    bad = 0
    for now, st, (bu, hu, hs, bf, playing), want in log:
        L._busy_until, L._hold_until, L._hold_strong_until, L._blend_from = bu, hu, hs, bf
        bad += L.update(st, now, playing=playing) != want
    assert len(log) > 1000 and bad == 0
