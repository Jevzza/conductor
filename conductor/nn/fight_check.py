"""Do CONDUCTOR_REAL_FIGHT, CONDUCTOR_CLASH and CONDUCTOR_NET_EAR do something? Asked before a round starts (nn/night.py). Made-up moments, seconds, no training."""
from __future__ import annotations

import numpy as np


def _m(near=0.0, inten=0.0, kills=None, **kw) -> dict:
    g = np.zeros((96, 18), np.float32)
    g[:, 10], g[:, 13], g[:, 1] = near / 30.0, inten, 1.0
    if kills is not None:
        g[:, 12] = np.asarray(kills, np.float32) / 10.0
    return dict({"game": g, "T": 96, "key": None, "src": "none", "held_s": None}, **kw)


def clash_points() -> dict:
    """The teachers' points on made-up moves: enemies near (medium music plays) and the clash 8.5 s away; and just after one"""
    from . import clash as CL, feedback as FB, loops as LP
    names = ("keep", "on it", "3 s late", "8 s early")

    def total(clash_in, ago, drops, wait):
        F, T = np.zeros((1, max(FB._WIDTHS)), np.float32), np.zeros((1, 4, FB.N + FB.N_EXTRA), np.float32)
        for k, x in {"wait": wait, "contact": ago <= 3, "in_fight": ago <= 3, "clash_in": clash_in, "clash_ago": ago, "release_s": 999.0,
                     "due": -120.0, "song_s": 90.0, "due_in": FB.NO_DUE, "due_build": FB.NO_DUE}.items():
            F[:, FB.FLAGS.index(k)] = x
        n = len(FB.FLAGS)
        F[:, n:n + 4] = 2.0, 0, 0, 0                                 # (a 2 s bar)
        F[:, n + 4:n + 10] = 0, 0, 0, 0, 0, clash_in if clash_in < 99 else 999.0
        L = F.shape[1] - len(FB.FLAGS_A) - len(FB.FLAGS_L)
        F[:, L:L + 5] = 99.0, FB.AHEAD_NONE, -1, FB.AHEAD_NONE, 2.0
        F[:, L + 5:] = FB.AHEAD_NONE, -1, 0, -1, 0, 0, 0
        c = lambda i, k, x: T.__setitem__((0, i, FB.C[k]), x)
        for i, d in enumerate(drops):
            for k in ("now skirmish", "now hot", "song has horde+", "song has skirmish+", "song has calm", "known", "since move", "fits on for"):
                c(i, k, 1)
            T[0, i, FB.N + 1 + FB.FILL + CL.KIND.index("drop_s")] = d
            if i:
                T[0, i, FB.N] = max(0.0, d - 4.0)
                T[0, i, FB.N + 1 + FB.FILL + CL.KIND.index("led")] = 1
                for k, x in (("in-song", 1), ("lands horde", 1), ("starts on bar", 1), ("lands on bar", 1), ("bars long", 0.5), ("lands after", d / 16.0), ("music left", 1)):
                    c(i, k, x)
        return FB.score(F, T, np.zeros((1, 4), bool))[0][0]
    s = total(8.5, 999.0, (999.0, 8.5, 11.5, 0.5), 1)
    late = total(999.0, 1.0, (999.0, 1.0, 3.0, 12.0), 0)
    print("  clash in 8.5 s:", dict(zip(names, np.round(s, 1).tolist())), "| a second after it: keep, drops 1 / 3 / 12 s on", np.round(late, 1).tolist())
    return {"a drop on the clash > 3 s late > medium > 8 s early": s[1] > s[2] > s[0] > s[3], "not foreseen: at once > later > never": late[1] > late[2] > late[0]}


def _hit() -> dict:
    """Being hit with nobody fought changes nothing"""
    from . import clash as CL, conductor_net as CN, feedback as FB, fight as FT, selftrain as ST
    a, b = _m(15.0, 0.0, met=[]), _m(15.0, 40.0, met=[])
    same = FT.cols(a) == FT.cols(b) and CL.flags(a) == CL.flags(b) and CN.horde_on(a) == CN.horde_on(b) and np.array_equal(ST.crowd_curve(a), ST.crowd_curve(b))
    x = np.arange(0.0, 30.0, 0.2)
    foe = np.where(x < 10, 0.0, np.where(x < 12, 4.0, 6.0))
    t = CL.clashes(CL.meets(x, foe, np.where(x < 11, 0.0, 1.0)))
    fut = _m(15.0, 0.0, met=[-30.0, -29.0, 6.0, 7.0, 30.0], met_ahead=True)
    f = dict(zip(FB.CL.FLAGS, CL.flags(fut)))
    blind = FT.cols(fut) == FT.cols(_m(15.0, 0.0, met=[-30.0, -29.0]))
    return {"being hit with nobody fought changes nothing": same, "a clash = the first kill among 3, once": len(t) == 1 and abs(t[0] - 11.0) < 0.05,
            "the teachers see the next clash, the net does not": abs(f["clash_in"] - 6.0) < 1e-6 and abs(f["clash_ago"] - 30.0) < 1e-6 and blind}


def probe() -> bool:
    import torch
    from . import clash as CL
    from . import conductor_net as CN, feedback as FB, fight as FT, net_ear as NH, selftrain as ST
    ok = {"both on": FT.ON and NH.ON, "the clash is on": CL.ON}
    if not all(ok.values()):
        print(ok)
        return False
    calm, war = _m(15.0, 30.0, met=[]), _m(15.0, met=np.arange(-20.0, 20.0, 0.4).tolist())
    first, gone = _m(15.0, met=[-0.4, -0.2]), _m(0.0, met=[])     # they met just before the decision
    ok["15 near, nobody fights: no crowd"] = not CN.horde_on(calm) and float(ST.crowd_curve(calm).max()) <= FT.WAIT_LEVEL + 1e-6
    ok["15 near and a fight: a crowd"] = CN.horde_on(war) and float(ST.crowd_curve(war).max()) >= 2.9
    ok["the flags tell them apart"] = CL.flags(calm)[0] == 1 and CL.flags(war)[4] == 1 and CL.flags(first)[1] == 1 and not any(CL.flags(gone)[:3])
    ok["the inputs do too"] = FT.cols(calm)[0] == 1.0 and FT.cols(war)[0] < 1e-6 and FT.cols(_m(held_s=5.0))[1:] == [1.0, 0.5]
    ok["its points are in force"] = {p[0] for p in CL.POINTS} <= {p[0] for p in FB.active_points()}
    ok["inputs are the last ones"] = tuple(FB.COLS[-len(FT.COLS):]) == FT.COLS and CN.NE == CN.NE_BASE + FB.N + NH.NCOL
    ok.update(_hit())
    ok.update(clash_points())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ear = NH.load(dev, NH.pack())
    torch.manual_seed(0)
    P = torch.rand(2, 1310, 80, device=dev) ** 4
    P[1, 430:560] *= 1e-3                                    # the same, with a hole where the join is
    segs = [{"key": "a", "t0": 0.0, "t1": 10.0, "at": 0.0}, {"key": "a", "t0": 10.0, "t1": 1e4, "at": 60.0}]
    rows = [("x", segs, {}, [], 10.0, "a", "AI blend")] * 2 + [("keep", segs[:1], {}, [], 10.0, None, "keep")] * 2
    z = NH.hear(ear, P, rows, [0, 1, 0, 1])
    ok["it hears a hole in a join; nothing where there is none"] = bool(torch.isfinite(z).all() and (z[0] - z[1]).abs().max() > 0.05 and not z[2:].any())
    for k, v in ok.items():
        print("  " + ("ok  " if v else "NOT ") + k, flush=True)
    return all(ok.values())
