"""2026-12-24: the blends' levels and low / high knobs (routes ...c{levels}{eq}): names, plans, and the live player's sound."""
import random

import numpy as np

from conductor import routes


def test_names_round_trip_and_old_names_stay():
    old = "gen8_818478001102h41t0r1"
    assert routes.gen_name(routes.gen_parse(old)) == old and not routes.has_ctl(old)
    new = "gen6_616402001100h00t0c01200312"
    p = routes.gen_parse(new)
    assert p["level"] == [0, 1, 2, 0, 0, 3] and p["eq"] == (1, 2) and routes.gen_name(p) == new and routes.has_ctl(new)


def test_off_draws_exactly_as_before(monkeypatch):
    monkeypatch.setattr(routes, "BLEND_CTL", False)
    names = [routes.gen_sample(random.Random(s), True) for s in range(50)] + [routes.short_sample(random.Random(s), 2) for s in range(50)]
    assert not any(routes.has_ctl(n) for n in names)


def test_every_drawn_blend_ends_clean(monkeypatch):
    """At the landing the old song is silent and the new one whole, whatever was drawn; no gain outside 0..1."""
    monkeypatch.setattr(routes, "BLEND_CTL", True)
    n = 0
    for s in range(400):
        r = random.Random(s)
        st = routes.short_sample(r, r.choice((1, 2))) if s % 2 else routes.gen_sample(r, r.random() < 0.5, r.choice((4, 8)))
        n += routes.has_ctl(st)
        plan = routes.gen_plan(st)
        for q in plan:
            xs, ys = zip(*q["pts"])
            assert list(xs) == sorted(xs) and min(ys) >= 0 and max(ys) <= 1.0001, (st, q)
        end = {q["lane"]: q["pts"][-1][1] for q in plan}
        for k in ("drums", "bass", "melody"):
            assert end["A " + k] == 0 and end["B " + k] == 1, (st, k)
        assert end.get("B low", 1) == 1 and end.get("B high", 1) == 1, st
    assert n > 100


def test_knobs_take_the_lows_and_give_them_back():
    m = routes.SR * 4
    t = np.arange(m) / routes.SR
    y = np.stack([np.sin(2 * np.pi * 60 * t) + np.sin(2 * np.pi * 800 * t)] * 2, 1).astype(np.float32)
    assert routes._knobs(y, {}, "B", m) is y
    z = routes._knobs(y, {"B low": [(0, 0), (0.9, 0), (1, 1)]}, "B", m)
    low = lambda q: float(np.sqrt(np.mean(routes._split(q, 200.0)[0][routes.SR:2 * routes.SR] ** 2)))
    assert low(z) < 0.05 * low(y)
    assert np.allclose(routes._knobs(y, {"B low": [(0, 1), (1, 1)]}, "B", m), y, atol=1e-4)
