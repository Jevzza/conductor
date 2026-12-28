"""2026-12-22: twelve held-out missions, the paired verdict, boards that know their code, and the two sound counts."""
import itertools
import json
import os

import numpy as np
import pytest

from conductor.nn import rounds as R, scoreboard as S

A, B_ = "old_aaaaaaaa", "new_bbbbbbbb"
K = {k: i for i, k in enumerate(S.KEYS)}


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("CONDUCTOR_SCOREBOARD_DIR", str(tmp_path))
    monkeypatch.setattr(S, "DEFAULT_SET", "12x1")
    return tmp_path


def blocks(missions, seeds, rates, rng, n=20, per=8.0):
    """[measures, blocks, seeds, 2]: every measure a share around its rate (default 0.5), `per` things a block."""
    X = np.zeros((len(S.KEYS), n * missions, seeds, 2))
    for i, key in enumerate(S.KEYS):
        if key not in S.MARK_KEYS:
            X[i, :, :, 0] = rng.binomial(int(per), rates.get(key, 0.5), X.shape[1:3])
            X[i, :, :, 1] = per
    return X


def save(tag, label, rates, code, rng_seed):
    ms, sd = S.parse_set(label)
    X = blocks(len(ms), len(sd), rates, np.random.default_rng(rng_seed))
    d = S.home(tag, code)
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, f"blocks{S.SFX}{S._set_sfx(label)}.npz"), X=X, strata=np.repeat(np.arange(len(ms)), 20),
             names=np.array([f"{s}_m{k}" for s, k in ms]), kinds=np.array(["held"] * len(ms)), clean=np.zeros(len(ms), bool),
             seeds=np.array(sd), keys=np.array(S.KEYS), epoch=S.RENDER_EPOCH, quick=False)


QUIET = {"silence": 0.0, "silence_bad": 0.0, "silence_crowd": 0.0}


# ── the missions ──
def test_sets():
    assert S.HELD12[:3] == S.HELD and len(set(S.HELD12)) == 12
    assert S.parse_set("3x3") == (S.HELD, (0, 1, 2)) and S.parse_set("12x1") == (S.HELD12, (0,)) and S.parse_set("12x2")[1] == (0, 1)
    for bad in ("4x3", "12", "12x0", "x"):
        with pytest.raises(RuntimeError):
            S.parse_set(bad)


def test_held_out_missions_never_train():
    hold = S._holdout()["hold"]
    if not hold or S._size(S.HELD12[0][0] + ".jsonl") is None:
        pytest.skip("no recordings here")
    for rec, k, a, b in S.held_out(S.HELD12):                 # (stops by itself when one is marked, in the hub, not held ...)
        assert b - a >= 12 * 60 and rec in hold
    assert not any("2026-12-22" in s for s, _ in S.HELD12)


def test_split_parts():
    mins = [29.5, 29.4, 28.7, 28.5, 25.0, 23.4, 23.2, 22.4, 21.2, 19.5, 12.9, 12.6]
    who = S.split_parts(mins, 5)
    load = [sum(m for m, w in zip(mins, who) if w == j) for j in range(5)]
    assert abs(sum(load) - sum(mins)) < 1e-9 and max(load) - min(load) < 14 and set(who) == set(range(5))
    assert S.split_parts(mins, 1) == [0] * 12 and S.split_parts([5.0], 3) == [0]


# ── the paired test ──
def by_hand(Xa, Xb, strata):
    """Every way to share the renders of each mission out, the slow way."""
    ids, n = np.unique(strata), Xa.shape[1]
    rs = [[X[strata == m][:, s].sum(0) for X in (Xa, Xb) for s in range(n)] for m in ids]
    ratio = lambda x: x[0] / x[1]
    obs, hits, ways = ratio(Xb.sum((0, 1))) - ratio(Xa.sum((0, 1))), 0, 0
    for pick in itertools.product(*[list(itertools.combinations(range(2 * n), n))] * len(ids)):
        a = sum(rs[i][j] for i, p in enumerate(pick) for j in p)
        b = sum(rs[i][j] for i, p in enumerate(pick) for j in range(2 * n) if j not in p)
        hits += abs(ratio(b) - ratio(a)) >= abs(obs) - 1e-9
        ways += 1
    return hits / ways


def test_perm_is_what_it_says():
    rng = np.random.default_rng(3)
    st = np.repeat([0, 1, 2], 5)
    Xa = np.stack([rng.binomial(9, 0.4, (15, 2)), np.full((15, 2), 9)], -1).astype(float)
    Xb = np.stack([rng.binomial(9, 0.5, (15, 2)), np.full((15, 2), 9)], -1).astype(float)
    q = S.perm_test(Xa[None], Xb[None], st)
    assert q["unit"] == "renders" and q["ways"] == 6 ** 3 and q["p"][0] == pytest.approx(by_hand(Xa, Xb, st))
    back = S.perm_test(Xb[None], Xa[None], st)                # worse is found exactly as easily as better
    assert back["p"][0] == q["p"][0] and back["diff"][0] == pytest.approx(-q["diff"][0])
    assert S.perm_test(Xa[None], Xa[None], st)["p"][0] == 1.0
    drawn = S.perm_test(Xa[None], Xb[None], st, limit=200)
    assert drawn["floor"] == 1 / 201 and abs(drawn["p"][0] - q["p"][0]) < 0.12


def test_perm_units_and_nothing_to_count():
    rng = np.random.default_rng(0)
    X = blocks(12, 1, {}, rng)
    q = S.perm_test(X, blocks(12, 1, {"once": 0.8}, rng), np.repeat(np.arange(12), 20))
    assert q["unit"] == "missions" and q["ways"] == 4096 and q["p"][K["once"]] == q["floor"] == 2 / 4096
    assert np.isnan(q["p"][K["marks"]])
    assert S.perm_test(X[:, :60], X[:, 60:120], np.repeat(np.arange(3), 20))["floor"] == 0.25    # 3 missions x 1 seed: no verdict possible


def test_perm_false_alarms():
    """Two equal nets whose renders differ as whole renders do: about 1 in 100 is called clear, not more."""
    rng, low, n = np.random.default_rng(5), 0, 0
    for _ in range(60):
        r = np.clip(0.5 + 0.08 * rng.standard_normal((20, 2, 12)), 0.05, 0.95)               # (20 measures, two nets, a render each)
        x = [np.stack([rng.binomial(40, r[:, j]), np.full((20, 12), 40)], -1)[:, :, None].astype(float) for j in (0, 1)]
        p = S.perm_test(x[0], x[1], np.arange(12))["p"]
        low, n = low + int((p < S.CLEAR_P).sum()), n + len(p)
    assert low / n < 0.02


# ── boards and comparing ──
def test_old_and_new_boards_compare_on_what_both_have(root):
    save(A, "3x3", QUIET, None, 1)
    save(B_, "12x1", dict(QUIET, once=0.9), S.code_hash(), 2)
    out = S.compare([A, B_])
    on = out["on"][0]
    assert on["missions"] == [f"{s}_m{k}" for s, k in S.HELD] and on["seeds"] == [0] and on["renders a net"] == 3
    assert not on["same code"] and on["codes"] == [None, S.code_hash()] and "DIFFERENT CODE" in on["warnings"][0]
    assert not any(r["clear"] for r in out["pairs"])          # three pairs of renders cannot show anything
    txt = S.show_compare(out)
    assert "3 missions x 1 seed " in txt and "DIFFERENT CODE" in txt and "too few renders" in txt


def test_two_old_boards_count_as_different_code(root):
    save(A, "3x3", QUIET, None, 1)
    save(B_, "3x3", dict(QUIET, once=0.8), None, 2)
    out = S.compare([A, B_])
    assert not out["on"][0]["same code"] and out["on"][0]["renders a net"] == 9
    assert {r["measure"]: r for r in out["pairs"]}["once"]["clear"] == "b better"
    assert os.path.exists(root / f"compare_{A}_vs_{B_}{S.SFX}.json")


def test_boards_with_nothing_in_common(root):
    Sa = {"names": ["x_m0"], "kinds": ["held"], "seeds": [0], "X": np.zeros((1, 1, 1, 2)), "strata": np.zeros(1, int), "clean": [False]}
    with pytest.raises(RuntimeError, match="in common"):
        S.shared(Sa, dict(Sa, seeds=[1]))


def test_same_code_is_picked(root):
    now = S.code_hash()
    save(A, "3x3", QUIET, None, 1)
    save(A, "12x1", QUIET, "0123456789ab", 1)
    save(A, "12x1", QUIET, now, 1)
    save(B_, "12x1", QUIET, now, 2)
    save(B_, "3x3", QUIET, None, 2)
    out = S.compare([A, B_])
    assert out["on"][0]["same code"] and out["on"][0]["codes"] == [now, now] and not out["on"][0]["warnings"]
    d = json.load(open(S.compare_path(A, B_, "12x1", now), encoding="utf-8"))
    assert d["rule"] == S.COMPARE_RULE and d["on"]["renders a net"] == 12
    assert S.compare([A, B_], label="3x3")["on"][0]["codes"] == [None, None]


@pytest.mark.parametrize("new, passes", [({"once": 0.8}, True), ({"fit": 0.8}, True), ({"answered": 0.8}, False), ({}, False),
                                         ({"once": 0.8, "fit": 0.2}, False), ({"fit": 0.8, "plain": 0.8}, False),
                                         ({"once": 0.8, "silence_bad": 0.3}, False)])
def test_promotion(root, new, passes):
    now = S.code_hash()
    save(A, "12x1", QUIET, now, 1)
    save(B_, "12x1", dict(QUIET, **new), now, 2)
    pr = S.compare([A, B_])["promotion"][0]
    assert pr["passes"] is passes, pr
    if new.get("fit") == 0.2:
        assert pr["clearly worse on"] == ["fit"] and pr["better on"] == ["once"]


# ── the round's verdict ──
row = lambda m, **k: dict({"measure": m, "a_ci": [0.1, 0.2], "b_ci": [0.1, 0.2], "separate_dir": None, "paired": "no clear difference",
                           "clear": None}, **k)


def test_verdict():
    assert R.verdict([row("once", clear="b better"), row("fit")])["verdict"] == "improved"
    assert R.verdict([row("once", clear="b better"), row("fit", clear="a better")])["verdict"] == "mixed"
    assert R.verdict([row("plain", clear="a better")])["verdict"] == "worse"
    assert R.verdict([row("once", separate_dir="b better"), row("hits", clear="b better")])["verdict"] == "flat"
    quiet = row("silence_bad", clear="a better", a_ci=[0, 0.001], b_ci=[0, 0.01])               # both within the goal line
    assert R.verdict([quiet])["verdict"] == "flat"
    v = R.verdict([row("fidget", paired="a better"), row("once", paired="a better")])           # PARENT_ON: as before
    assert v["verdict"] == "flat" and v["not a parent"] == ["fidget"]
    old = {k: x for k, x in row("fit", separate_dir="b better").items() if k != "clear"}          # a compare file from before
    assert R.verdict([old])["verdict"] == "improved"


def test_decide_plays_the_parent_again_when_the_code_changed(root, monkeypatch, tmp_path):
    code, played, notes = ["1" * 12], [], []
    monkeypatch.setattr(S, "code_hash", lambda *a: code[0])
    monkeypatch.setattr(S, "tag_of", lambda m: os.path.basename(m))
    monkeypatch.setattr(S, "_tag", lambda m: os.path.basename(m))

    def play(st, model, lf):
        if R._board_current(R.board_of(model)):
            return
        played.append(model)
        save(model, "12x1", dict(QUIET, once=0.8 if model == B_ else 0.5), code[0], 1 if model == A else 2)
        json.dump({"g4 rule": S.G4_RULE, "epoch": S.RENDER_EPOCH, "g2 rule": S.G2_RULE, "set": "12x1", "quick": False}, open(R.board_of(model), "w"))
    monkeypatch.setattr(R, "scoreboard", play)
    monkeypatch.setattr(R, "compare_rows", lambda a, b, lf: dict(S.compare([a, b]), on=S.compare([a, b])["on"][0]))
    monkeypatch.setattr(R, "log", lambda st, k, ph, ev, **kv: notes.append((ev, kv)))
    monkeypatch.setattr(R, "ROOT", str(tmp_path / "rounds"))
    st = {"pass": "p", "parent0": {"path": A}, "best": None, "rounds": [], "max_rounds": 5, "flat_run": 0, "status": "running"}
    rnd = {"net": {"path": B_}}
    st["rounds"].append(rnd)
    R.phase_scoreboard(st, 1, rnd)
    assert played == [A, B_]
    R.phase_scoreboard(st, 1, rnd)
    assert played == [A, B_]                                  # the same code: nothing is played twice
    code[0] = "2" * 12
    R.phase_decide(st, 1, rnd)
    assert played == [A, B_, A, B_] and notes[0][0] == "NOTE"
    assert rnd["verdict"]["verdict"] == "improved" and rnd["verdict"]["on"]["codes"] == ["2" * 12] * 2


# ── the code ──
def test_code_hash(tmp_path):
    f = tmp_path / "a.py"
    h = lambda b: (f.write_bytes(b), S.code_hash(str(tmp_path), ("a.py", "gone.py")))[1]
    one = h(b"x = 1\ny = 2\n")
    assert h(b"# a remark\r\nx = 1  \r\n\r\n    # one more\r\ny = 2\r\n") == one and len(one) == 12
    assert h(b"x = 1\ny = 3\n") != one and h(b"x = 1\n  y = 2\n") != one
    assert all(os.path.exists(os.path.join(S.HERE, *x.split("/"))) for x in S.CODE_FILES)


# ── stuck in a stretch, build-ups left again ──
def cue(t, start, title="A", reason="net:land_now", net=True, delay=0.0, **k):
    return dict({"t": t, "start": start, "title": title, "reason": reason, "net": net, "delay": delay, "action": "play", "cue": "", "same_song": True}, **k)


def test_stays():
    rep = {"timeline": [[0.0], [200.0]], "cues": [
        cue(-10.0, 0.0, reason="start:calm", net=False),       # heard from 10 s into the song
        cue(20.0, 10.0, delay=5.0), cue(50.0, 10.0), cue(75.0, 12.0, reason="net:own_build/bridge"), cue(82.0, 12.0),
        cue(100.0, 0.0, "B", reason="net:own_build/bridge"), cue(120.0, 90.0, "B")]}
    x = S.stays(rep)
    assert [q["title"] for q in x["stays"]] == ["A", "B"] and x["stays"][0]["s"] == 100.0
    assert x["stays"][0]["inside"] == pytest.approx(99.5) and 31 <= x["stays"][1]["inside"] <= 32
    assert x["own builds"] == 2 and x["left early"] == 1
    assert x["stuck s"] == 36.0 and x["time s"] == 200.5       # song A from 64 s on
    s = S.stays_of({"m_s0": x})
    assert s["stuck stays"] == 1 and s["longest s"] == pytest.approx(99.5) and "A (m_s0" in s["longest in"]
    assert s["stuck share"] == pytest.approx(36 / 200.5)
    assert S.stays({"timeline": [], "cues": []})["stays"] == []


def test_info_lines_are_not_ticks():
    from conductor.nn import goal_check as GC
    b = {"measures": {}, "counts": {}, "stays": S.stays_of({"m_s0": {"stays": [{"title": "A", "t0": 0, "s": 99, "inside": 95.0}], "time s": 100.0, "stuck s": 31.0,
                                                                     "own builds": 4, "left early": 1}})}
    t = S.ticks(b)
    assert t["info"]["stuck in one stretch of a song"]["measured"].startswith("31.0 %") and "25 %" in t["info"]["build-ups left again"]["measured"]
    assert t["goals"] == GC.ticks(b)["goals"] and "  i build-ups left again" in GC.show(t)
    assert S.ticks({"measures": {}}) == GC.ticks({"measures": {}})  # a board from before: nothing added


def test_a_render_becomes_a_board_in_its_codes_folder(root, monkeypatch):
    monkeypatch.setattr(S, "_info", lambda rec: {"spans": [(0.0, 120.0)] * 9})
    monkeypatch.setattr(S, "canon_moments", lambda rec, k: [(30.0, "crowd", "major")])
    monkeypatch.setattr(S, "_marks_of", lambda rec, k: [])
    now = S.code_hash()
    n = 1200
    tl = [[round(i * 0.1, 1), 0.0, 0.0, 1.0, 1.0, 0, 1.0, 1, 1] for i in range(n)]
    for stem, k in S.HELD12:
        for c in (None, now):
            p = S.render_path(A, stem, k, 0, code=c)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            json.dump({"epoch": S.RENDER_EPOCH, "model": "old.pt", "set": "held", "code": c or "older", "minutes": 2.0, "timeline cols": list(S.TL_COLS),
                       "timeline": tl, "cues": [cue(0.0, 0.0, reason="start:calm", net=False), cue(40.0, 5.0)], "layers": []}, open(p, "w"))
    b = S.score(A, tracks={}, label="12x1")
    assert b["render code"] == now and b["set"] == "12x1" and b["complete"] and b["path"] == S.board_for(A) == S.board_path(A)
    assert b["intervals over"] == "whole missions" and b["stays"]["stays"] == 12
    assert R._board_current(R.board_of(A))
    os.remove(S.render_path(A, *S.HELD12[5], 0, code=now))
    os.remove(S.render_path(A, *S.HELD12[5], 0))
    with pytest.raises(RuntimeError, match="incomplete"):
        S.score(A, tracks={}, label="12x1")


def test_a_board_by_an_older_rule_is_counted_again(root, monkeypatch, capsys):
    def old(tag, label):
        save(tag, label, QUIET, None, 1)
        os.rename(root / tag / f"blocks{S.SFX}.npz", root / tag / "blocks_g4r3.npz")
    seen = []
    monkeypatch.setattr(S, "score", lambda tag, at=None, **k: (seen.append((tag, at)), save(tag, at[1], QUIET, at[0], 1)))
    old(A, "3x3")
    old(B_, "3x3")
    assert S.compare([A, B_])["on"][0]["renders a net"] == 9 and seen == [(A, (None, "3x3")), (B_, (None, "3x3"))]
    S.compare([A, B_])
    assert len(seen) == 2 and (root / A / "blocks_g4r3.npz").exists()                             # once; the old one stays
    monkeypatch.setattr(S, "score", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no renders")))
    old("lost_1", "3x3")
    assert S.recount("lost_1") == [] and "cannot be counted" in capsys.readouterr().err


# ── the 2026-12-22 scoring rules ──
class Grid:
    """A song with a bar line every 2 s."""
    tempo, beats, segments = 120.0, [0.0], []

    def next_bar(self, p):
        return float(np.ceil(p / 2.0) * 2.0)


CALM, BUILD, HORDE = 0, 2, 4


def play(moments, cues=(), layers=(), foe=(), part=(), secs=60, boss=0):
    """One render of `secs` s: enemies near and the part heard change at (second, value)."""
    n = secs * 10
    at = lambda ch, v0: np.concatenate([[v0] * 0] + [[v] * int(round((b - a) * 10)) for (a, v), (b, _) in
                                                      zip([(0, v0)] + list(ch), list(ch) + [(secs, 0)])])
    f, p = at(foe, 5.0), at(part, HORDE)
    tl = [[round(i * 0.1, 1), float(f[i]), 0.0, 1.0, 1.0, boss, 1.0, int(p[i]), int(p[i])] for i in range(n)]
    rep = {"timeline cols": list(S.TL_COLS), "timeline": tl, "layers": [{"t": x, "in": 0.0, "what": "hit", "move": "hit"} for x in layers],
           "cues": [cue(0.0, 0.0, reason="start:calm", net=False)] + list(cues)}
    m = S.measures(rep, [(x, "special", "medium") for x in moments], tracks={"A": Grid(), "B": Grid()})
    return {k: m[k][0].sum() for k in ("once", "answered", "fidget")}


@pytest.fixture
def plain_moments(monkeypatch):
    from conductor.nn import goal_check as GC
    monkeypatch.setattr(GC, "recount", lambda tiered, t, foe: tiered)


def test_late_bar(plain_moments):
    from conductor.nn.goal_check import Bars
    b = Bars([cue(0.0, 0.0)], {"A": Grid()})
    assert b.due(20.5) == pytest.approx(22.0) and b.due(21.4) == pytest.approx(22.0)
    assert b.due(21.6) == pytest.approx(24.0) and b.due(22.0) == pytest.approx(24.0)
    assert Bars([], {}).due(21.9) == pytest.approx(23.9)      # no beat grid: a whole bar on, as before
    assert play([21.7], layers=[24.0])["once"] == 1           # 0.3 s before the line: the next one will do
    assert play([21.7], layers=[22.0])["once"] == 1
    assert play([21.7], layers=[24.5])["answered"] == 0
    assert play([21.2], layers=[24.0])["answered"] == 0       # 0.8 s: it had the time


def test_second_answer_the_crowd_asks_for(plain_moments):
    jump = lambda t, **k: cue(t, 10.0, **k)
    crowd, back = [(26.0, 20.0)], [(20.0, CALM), (28.0, HORDE)]
    base = dict(moments=[19.0], layers=[20.0])
    assert play(**base)["once"] == 1
    fits_after = play(**base, cues=[jump(28.0)], foe=crowd, part=back)
    assert fits_after["answered"] == 1 and fits_after["once"] == 1
    assert play(**base, cues=[jump(26.6)], foe=[(26.0, 40.0)], part=[(20.0, CALM), (26.6, HORDE)])["once"] == 1       # only just a crowd
    assert play(**base, cues=[jump(28.0)], foe=crowd, part=[(20.0, CALM)])["once"] == 0                    # it lands on calm again
    assert play(**base, cues=[jump(27.0)], foe=[], part=[])["once"] == 0                                  # it fitted, and still does
    assert play(**base, cues=[jump(27.9)], foe=crowd, part=back, )["once"] == 1
    hit = dict(base, layers=[20.0, 27.9])
    assert play(**hit, cues=[jump(27.9)], foe=crowd, part=back)["once"] == 0                              # a hit is never excused
    lead = dict(lead=True, dur=3.0)                            # a blend is judged where it lands, not where it starts
    assert play(**base, cues=[jump(27.0, **lead)], foe=crowd, part=[(20.0, CALM), (29.9, HORDE)])["once"] == 1
    assert play(**base, cues=[jump(27.0, **lead)], foe=crowd, part=[(20.0, CALM), (27.5, HORDE), (29.5, CALM)])["once"] == 0


def test_leaving_a_stuck_song_is_due(plain_moments):
    from conductor.nn import goal_check as GC
    loop = [cue(float(t), 10.0) for t in range(20, 100, 20)]
    leave = cue(110.0, 0.0, "B", same_song=False, song_s=110.0, song_len=400.0)
    kw = dict(moments=[], secs=130, foe=[(5.0, 20.0)])
    stuck, calm, free = (play(**kw, cues=c + [leave], part=p) for c, p in ((loop, []), (loop, [(1.0, 3), (105.0, 2)]), ([], [])))
    keep = play(**kw, cues=loop, part=[])
    assert stuck["fidget"] == keep["fidget"] and free["fidget"] == 1
    rep = lambda part, cues: {"timeline cols": list(S.TL_COLS), "cues": [cue(0.0, 0.0, net=False)] + cues + [leave],
                              "timeline": [[round(i * 0.1, 1), 5.0, 0.0, 1.0, 1.0, 0, 1.0, part, part] for i in range(1300)]}
    cut = lambda part, cues: GC.song_changes(rep(part, cues), {"A": Grid(), "B": Grid()})["cut short"]
    assert cut(HORDE, loop) == 0 and cut(3, loop) == 0        # skirmish, horde, peak: wanted
    assert cut(BUILD, loop) == 1 and cut(HORDE, []) == 1      # a build going round, or a song that just plays on: cut short
