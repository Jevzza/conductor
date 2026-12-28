"""The teachers' target as two decisions, a teacher that is checked before it teaches, and honest training numbers
(training fix 2026-12-19, plan C1-C4, A4, A5). Training only: nothing here runs in the game.

Until now the target was one softmax over every row of the move list, "keep playing" included. Keep lost to the noisiest
of 115 judge scores: the teachers' own pick broke "no flurry of moves" 59 % of the time and kept playing only 18 % of it,
and the game then used that soft target as a hard argmax. Here the target has two parts, both learned by the one net:

  move now?    yes / no. Yes only where something can justify a move (`justified`: a major / medium moment, a mark in
               reach, the part not fitting the crowd, the song running into the wrong part, the song near its length,
               the music out with the lull over) AND the rule points on balance favour some move over staying
               (`go_target`). The judge has no say in stay-or-move.
  which move?  the softmax over the moves only (`which_target`); with CONDUCTOR_TGT_RULE_MASK, only over moves the rule
               points do not rank below staying.

Also here: the judge shrunk toward each decision's mean by its own reliability (`shrink_judge`), the song-match teacher
earning its weight on held-out pairs (`match_earns`), agreement as regret (`regret`), the exam's rows as tensors
(`points_t`, `exam_t`), the teacher's pass marks (`teacher_exam`, `teacher_passes`), the net against its teacher
(`net_within`), the marks on the made-up copies (`copy_warps`, `mark_copies`), and a small tuner of the teacher weights
against the pass marks on cached renders (`tune`; its result is written to a file and never applied by itself).

Everything that works on tensors takes them on whatever device they are on (conductor_net.run: the graphics card).
numpy is used only where existing numpy code is wrapped (feedback._V, mark_reward.score).

    python -m conductor.nn.teacher_target flags [--need NAME,NAME] [--sidecar models/<net>.env.json] [--steps N]
                                                  the package's own switch rules (+ nn/preflight.py's); exit 5 on a problem
    python -m conductor.nn.teacher_target passes <conductor_net_report_teacher.json>     exit 3 when the teacher fails
    python -m conductor.nn.teacher_target fit <conductor_net_report.json>                exit 4 when the net does not fit it
    python -m conductor.nn.teacher_target tune <teacher_parts_*.pt> [--tag T] [--rounds N] [--pop N]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MOMENT_BACK_S = 10.0             # a major / medium moment justifies a move this long after it (scoreboard.MOMENT_BACK_S)
RUN_INTO_S = 12.0                # the song turns into the wrong part within this: leaving before it is justified
MIN_ROWS = 100                   # an exam row with fewer moments is reported, not judged
WITHIN = 0.10                    # the net against its teacher: every row within this
# the judge copies' own spread per move is known from 5 copies only (4 degrees of freedom: +/- 70 %). Measured on the
# cached readings of pass 20 / 21 (20,000 decisions): the per-move spread differs within a decision hardly more than
# chance alone gives (variance of it 0.64 against 0.50; the spread of copies 0,1 says nothing about copies 2,3: r 0.01).
# So each move's noise is the decision's pooled one with this many degrees of freedom, plus its own 4.
PRIOR_DOF = 20.0
SIL_STEP = 0.4                   # s: the grid the silence share is counted on
LULL_NEAR, LULL_S = 3.0, 10.0    # a real lull: this many near or fewer for this long, no boss (docs/goals.md)
EXIT_TEACHER, EXIT_FIT, EXIT_FLAGS = 3, 4, 5
ROW_CROWD = "silence chosen with a crowd arriving (count)"
ROW_SILENCE = "silence outside a real lull, marked stretches and the mission end (share of time)"
ROW_SIL_LITERAL = "silence outside marked stretches and the mission end (share of time; the plan's wording)"
ROW_GO_MAJOR = "the move-now target says yes on major moments"
ROW_KEEP = "keeps playing (share of decisions)"
B_CROWD_POINT = "no silence into a crowd"                # feedback._NEW_REST (CONDUCTOR_FB_REST_SPAN): examined only
# (row, field, "<=" / ">=" / "==", limit): the teachers' column must meet every one before a net learns from it.
# A rule is judged where it can be kept (KEPT: of the moments where some move on offer, staying included, keeps the rule,
# how often the pick breaks it). Measured on the unseen missions' real decisions and moves (2026-12-19, 4,000 of them):
# at 26 % of the moments of "a fight doesn't run into the song's calm part" EVERY row breaks it (no move lands before the
# calm part, and staying runs into it), so the plain "wrong" of that row cannot go under 0.26 for any teacher or net and
# a limit of 0.10 on it would refuse every run for ever. The other two rows can always be kept (staying keeps them): for
# them KEPT is the plain "wrong". The plain number stays in every row beside it.
KEPT = "wrong where it could be kept"
LIKELY = "right where it is likely"                         # (feedback.LIKELY)
PASS_MARKS = (("no flurry of moves", KEPT, "<=", 0.15),
              ("leaves the music alone without a reason", KEPT, "<=", 0.10),
              ("a fight doesn't run into the song's calm part", KEPT, "<=", 0.10),
              (ROW_CROWD, "count", "==", 0),
              ("a major moment gets a real move", "right when it could", ">=", 0.80),
              (ROW_SILENCE, "share", "<=", 0.02),
              (ROW_GO_MAJOR, "share", ">=", 0.90))
if os.environ.get("CONDUCTOR_FB_ONE_ANSWER", "0") == "1" and os.environ.get("CONDUCTOR_FB_HELD2", "0") == "1":
    # 2026-12-22 (audit): with the deadline in the points (feedback.HELD2) these rows say "heard by the moment's bar line", "not
    # again within 8 s" and "no part it has to leave at once" - nothing asked the teachers any of it before
    PASS_MARKS = PASS_MARKS + (("a medium moment gets a quick insert or layer", "right when it could", ">=", 0.80),
                               ("no layer on top of the last one", KEPT, "<=", 0.05),
                               ("a calm or build part gets the time to play", KEPT, "<=", 0.15))
FIGHT_MARKS = (("a drop-out shows what holds the player", "right when it could", ">=", 0.70),   # 2026-12-26: the user's answers of the
               ("enemies near and no fight yet: medium", "right when it could", ">=", 0.60),      # listening rounds: nothing asked the teachers
               ("the first blow gets the drop", "right when it could", ">=", 0.75))               # for them (28 / 21 / 63 % for pass 31's net)
if os.environ.get("CONDUCTOR_REAL_FIGHT", "0") == "1" and os.environ.get("CONDUCTOR_CLASH", "0") == "1":
    FIGHT_MARKS = FIGHT_MARKS[:2] + (("the drop lands on the clash", "right when it could", ">=", 0.70),)     # 2026-12-26 (nn/clash.py); the line is a first guess
if os.environ.get("CONDUCTOR_REAL_FIGHT", "0") == "1":
    PASS_MARKS = PASS_MARKS + FIGHT_MARKS
if os.environ.get("CONDUCTOR_KNOWN", "0") == "1":            # 2026-12-27 (nn/known.py): these two ask what really came afterwards,
    PASS_MARKS = tuple(x for x in PASS_MARKS if x[0] not in (ROW_CROWD, ROW_SILENCE))   # and no forecast is always right: printed, not judged
    # and a clash is asked for only where it is likely: over all of them a third of the row was clashes in 1 or 2 of the 6 futures,
    # so the way to pass it was to gamble (4th review: the tuned weight was the heaviest of all, and needless moves went up by half)
    PASS_MARKS = tuple((x[0], LIKELY, *x[2:]) if x[0] == "the drop lands on the clash" else x for x in PASS_MARKS)
REASONS = ("a major / medium moment", "a mark in reach", "a guess mark in reach", "a mission-end mark in reach",
           "the part does not fit the crowd", "the song runs into the wrong part", "the song is near its length or ending",
           "the music is out and the lull is over",
           # 2026-12-21 (pass 24; never true without its flags): without these the yes / no target said "stay" there, whatever
           # the points said - the teachers sat on a song that isn't calm at 64 % of the hub moments with a right move on offer
           "the next part won't fit as it arrives", "the song ran into a part that doesn't fit", "the hub plays music that isn't calm")


class Switches:
    """Package C's training switches and knobs, read from the environment when a run starts. Every switch is off unless
    it is exactly "1"; a knob only acts when its switch is on."""
    def __init__(self, env=None):
        e = os.environ if env is None else env
        on = lambda n: e.get(n, "0") == "1"
        num = lambda n, d: float(e.get(n, "") or d)
        self.GO = on("CONDUCTOR_TGT_GO")                         # C1: the two-part target and loss, move-now reads the move inputs
        self.RULE_MASK = on("CONDUCTOR_TGT_RULE_MASK")           # C1: "which move" only over moves the rules do not rank below keep
        self.SHRINK = on("CONDUCTOR_JUDGE_SHRINK")               # C2: the judge shrunk by its own reliability
        self.MATCH_EARN = on("CONDUCTOR_W_MATCH_EARN")           # C2: song match weighs 0 unless it earns > 60 %
        self.MARK_COPIES = on("CONDUCTOR_TGT_MARK_COPIES")       # C4: made-up copies get the mark target
        self.MARK_SPLIT = on("CONDUCTOR_TGT_MARK_SPLIT")         # the unseen share of the marks stays out of training everywhere
        self.KL_STOP = on("CONDUCTOR_TGT_KL_STOP")               # A4: early stop and best weights on held-out KL
        self.STAKE_FIX = on("CONDUCTOR_STAKE_FIX")               # A4: the stake that weighs every moment alike is dropped
        self.FORE_FIX = on("CONDUCTOR_FORE_DROP_FIX")            # forecast dropout on the forecast's own columns
        self.PREFLIGHT = on("CONDUCTOR_TGT_PREFLIGHT")           # A5: the teacher exam inside the run; exit 3 when it fails
        self.EXAM = on("CONDUCTOR_TGT_EXAM")                     # C3b: the net against its teacher after each round
        self.SIL_GUESS = on("CONDUCTOR_TGT_SIL_GUESS")           # the guessed no-music stretches also count as "silence belongs"
        self.LEVEL_SILENT = on("CONDUCTOR_TGT_LEVEL_SILENT")     # the level teacher hears a silent row as silence
        self.GO_FLOOR = num("CONDUCTOR_TGT_GO_FLOOR", 0.1)       # "which move" batches: the weight of a decision that says stay
        self.GO_MARGIN = num("CONDUCTOR_TGT_GO_MARGIN", 1e-4)    # the rules favour a move by more than this
        self.W_GO = num("CONDUCTOR_W_GO", 1.0)
        self.NB_GO = int(num("CONDUCTOR_NB_GO", 512))            # decisions a step for the move-now output (0: the batch's own)
        self.W_JUDGE = num("CONDUCTOR_W_JUDGE", 1.0)             # (with CONDUCTOR_JUDGE_SHRINK)
        mx = e.get("CONDUCTOR_TGT_MARK_X", "")
        self.MARK_X = float(mx) if mx not in ("", None) else None   # the marked stretches' oversample; unset = mark_reward.OVERSAMPLE

    def any(self) -> bool:
        return any(v is True for v in vars(self).values()) or self.MARK_X is not None


def float_or(x, d: float) -> float:
    try:
        return float(x) if x not in (None, "") else float(d)
    except ValueError:
        return float(d)


def flag_problems(env=None, steps=None, need=(), sidecar=None, teacher_only: bool = False) -> list:
    """What is wrong with a run's package C switches ([] = fine). With a switch file given, nn/preflight.py checks it
    against the training switches too (the file's CONDUCTOR_MOVE_NOW must be the run's CONDUCTOR_TGT_GO)."""
    e = {k: str(v) for k, v in (os.environ if env is None else env).items() if k.startswith("CONDUCTOR_")}
    on = lambda n: e.get(n, "0") == "1"
    bad = [f"{n} is needed and is not on" for n in need if not on(n)]
    for n, d in (("CONDUCTOR_TGT_GO_FLOOR", 0.1), ("CONDUCTOR_TGT_GO_MARGIN", 1e-4), ("CONDUCTOR_W_GO", 1.0), ("CONDUCTOR_NB_GO", 512),
                 ("CONDUCTOR_W_JUDGE", 1.0), ("CONDUCTOR_TGT_MARK_X", 1.0)):
        try:
            v = float(e.get(n, "") or d)
            if v < 0 or (n == "CONDUCTOR_TGT_GO_FLOOR" and v > 1):
                bad.append(f"{n}={e.get(n)!r} is out of range")
        except ValueError:
            bad.append(f"{n}={e.get(n)!r} is not a number")
    if on("CONDUCTOR_TGT_GO"):
        for n in ("CONDUCTOR_FREE", "CONDUCTOR_TIERS", "CONDUCTOR_STATE_IN"):
            if not on(n):
                bad.append(f"CONDUCTOR_TGT_GO is on but {n} is not (the move-now target is built from the rule points, the game "
                           f"moments and what the net already did)")
        if on("CONDUCTOR_GOALS_1219") and on("CONDUCTOR_MARK_OVERRIDE_ALL"):
            bad.append("CONDUCTOR_TGT_GO with CONDUCTOR_MARK_OVERRIDE_ALL=1: a mark would replace every other teacher")
    if teacher_only and not on("CONDUCTOR_FREE"):
        bad.append("the teacher exam needs CONDUCTOR_FREE=1 (it reads the rule points)")
    if on("CONDUCTOR_TGT_GO") and float_or(e.get("CONDUCTOR_NB_GO"), 512) == 0 and float_or(e.get("CONDUCTOR_TGT_GO_FLOOR"), 0.1) == 0:
        bad.append("CONDUCTOR_NB_GO=0 with CONDUCTOR_TGT_GO_FLOOR=0: the move-now output would never be shown a decision that stays")
    if on("CONDUCTOR_TGT_RULE_MASK") and not on("CONDUCTOR_TGT_GO"):
        bad.append("CONDUCTOR_TGT_RULE_MASK is on but CONDUCTOR_TGT_GO is not (it would do nothing)")
    if on("CONDUCTOR_TGT_KL_STOP"):
        try:
            ms, sp = int(e.get("CONDUCTOR_MIN_STEPS", "600")), int(e.get("CONDUCTOR_STEP_PATIENCE", "3"))
            if steps is not None and ms >= int(steps):
                bad.append(f"CONDUCTOR_TGT_KL_STOP is on but CONDUCTOR_MIN_STEPS={ms} is not below the {int(steps)} steps (it could never stop)")
            if sp <= 0:
                bad.append("CONDUCTOR_TGT_KL_STOP is on but CONDUCTOR_STEP_PATIENCE is 0 (the stop is off)")
        except ValueError:
            bad.append("CONDUCTOR_MIN_STEPS / CONDUCTOR_STEP_PATIENCE are not whole numbers")
    for n in ("CONDUCTOR_TGT_PREFLIGHT", "CONDUCTOR_TGT_EXAM"):
        if on(n) and not on("CONDUCTOR_FREE"):
            bad.append(f"{n} is on but CONDUCTOR_FREE is not (the exam reads the rule points)")
    if on("CONDUCTOR_TGT_PREFLIGHT") and not on("CONDUCTOR_FB_REST_SPAN"):
        bad.append("CONDUCTOR_TGT_PREFLIGHT is on but CONDUCTOR_FB_REST_SPAN is not (silence into a crowd could not be counted)")
    for n in ("CONDUCTOR_TGT_MARK_COPIES", "CONDUCTOR_TGT_MARK_SPLIT"):
        if on(n) and not on("CONDUCTOR_MARKS"):
            bad.append(f"{n} is on but CONDUCTOR_MARKS is not (there are no marks to work on)")
    if e.get("CONDUCTOR_TGT_MARK_X", "") != "" and not on("CONDUCTOR_MARKS"):
        bad.append("CONDUCTOR_TGT_MARK_X is set but CONDUCTOR_MARKS is not")
    if "CONDUCTOR_MOVE_NOW" in e and e["CONDUCTOR_MOVE_NOW"] not in ("", "0"):
        bad.append("CONDUCTOR_MOVE_NOW is set in the training environment: it belongs in the net's switch file only "
                   "(nn/preflight.py writes it from CONDUCTOR_TGT_GO)")
    if sidecar is not None:
        from . import preflight as PF
        bad += PF.check(sidecar, {k: v for k, v in e.items() if k != "CONDUCTOR_MOVE_NOW"})
    return bad


def _dev(device=None):
    import torch
    return device or ("cuda" if torch.cuda.is_available() else "cpu")


def _t(x, device=None, dtype=None):
    """A tensor of x on `device` (x: numpy or a tensor; a tensor with no device given stays where it is)."""
    import torch
    if torch.is_tensor(x):
        x = x if device is None else x.to(device)
    else:
        x = torch.as_tensor(np.asarray(x), device=_dev(device))
    return x if dtype is None else x.to(dtype)


def _np(x):
    import torch
    return x.detach().float().cpu().numpy() if torch.is_tensor(x) and x.dtype.is_floating_point else \
        x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


# ── C2: a quieter judge ──────────────────────────────────────────────────────────────────────────────────────────────
def shrink_judge(V, ok, prior_dof: float = PRIOR_DOF, full: bool = False):
    """The judge's reading of every move, shrunk toward its decision's mean by how far the judge copies can be trusted.
    V (copies, n, A): each copy's reading; ok (n, A) bool: the real rows (not "stays" slots).
    Per decision: the spread of the copies' mean across the moves (s2) holds the real differences (tau2) plus the copies'
    noise in that mean (n2), so tau2 = s2 - n2, and a move's reading counts for r = tau2 / (tau2 + its noise / copies).
    -> (jhat (n, A): the shrunk reading, 0 at the decision's mean and on "stays" rows; r_dec (n,): the decision's
    reliability). full=True: a dict with m (the unshrunk centred mean), r (per move), tau2, n2 as well. One copy: nothing
    can be measured, m is returned as it is."""
    import torch
    C = V.shape[0]
    okf = ok.to(V.dtype)
    cnt = okf.sum(1).clamp_min(2)
    d = (V - (V * okf).sum(2, keepdim=True) / cnt[None, :, None]) * okf          # each copy centred on its decision
    m = d.mean(0)
    if C < 2:
        r_dec = torch.ones(V.shape[1], device=V.device, dtype=V.dtype)
        return {"jhat": m, "r_dec": r_dec, "m": m, "r": okf, "tau2": None, "n2": None} if full else (m, r_dec)
    v = d.var(0, unbiased=True)                                                  # (n, A) the copies' spread on each move
    s2 = (m * m).sum(1) / (cnt - 1)                                              # spread across the moves
    pooled = v.sum(1) / cnt                                                      # the decision's mean copy noise
    n2 = pooled / C                                                              # ... as it sits in the mean of the copies
    tau2 = (s2 - n2).clamp_min(0)                                                # the real spread
    v_use = (v * (C - 1) + pooled[:, None] * prior_dof) / (C - 1 + prior_dof)     # each move's noise, steadied
    r = tau2[:, None] / (tau2[:, None] + v_use / C + 1e-9) * okf
    jhat = r * m
    r_dec = tau2 / (tau2 + n2 + 1e-9)
    return {"jhat": jhat, "r_dec": r_dec, "m": m, "r": r, "tau2": tau2, "n2": n2} if full else (jhat, r_dec)


def match_earns(fe_Q, sets, folds: int = 5, half_of=None, steps: int = 400, lr: float = 0.05, l2: float = 1e-3, full: bool = False):
    """What the song-match teacher (tempo gap, key gap, timbre: a 3-weight ranker) earns on rated transition pairs it did
    not learn from: `folds`-fold cross-validation by rated set, on the TRAINING half of the sets only (the test half
    stays the gate's). fe_Q (items, 3): the three features of every rated item; sets: transition_test's sets.
    All folds are fitted at once as one (folds, 3) weight tensor, as conductor_net.run fits its one (Adam, same steps).
    -> the share of held-out pairs ordered as rated (ties count half); full=True: (share, {pairs, per fold})."""
    import torch
    if half_of is None:
        from .transition_test import half as half_of
    pa, pb, pf, k = [], [], [], 0
    for i, s in enumerate(sets):
        if half_of(i) != "train":
            continue
        ids = s["ids"]
        pr = [(ids[s["best"]], ids[j]) for j in range(len(ids)) if j != s["best"]]
        if s.get("kind") == "quad" and s.get("worst") is not None:
            pr += [(ids[j], ids[s["worst"]]) for j in range(len(ids)) if j not in (s["best"], s["worst"])]
        pa += [a for a, _ in pr]
        pb += [b for _, b in pr]
        pf += [k % folds] * len(pr)
        k += 1
    if not pa or k < folds:
        return (0.5, {"pairs": len(pa), "sets": k}) if full else 0.5
    dev = fe_Q.device
    D = (fe_Q[torch.tensor(pa, device=dev)] - fe_Q[torch.tensor(pb, device=dev)]).float()      # (P, 3) better - worse
    fold = torch.tensor(pf, device=dev)
    tr = (fold[:, None] != torch.arange(folds, device=dev)[None]).float()                     # (P, folds): trains that fold
    W = torch.zeros(folds, 3, device=dev, requires_grad=True)
    opt = torch.optim.Adam([W], lr=lr)
    for _ in range(steps):
        loss = ((torch.nn.functional.softplus(-(D @ W.T)) * tr).sum(0) / tr.sum(0).clamp_min(1)).sum() + l2 * (W ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    W = W.detach()
    z = (D * W[fold]).sum(1)                                                                   # each pair by the fold that never saw it
    hit = (z > 0).float() + 0.5 * (z == 0).float()
    acc = float(hit.mean())
    if not full:
        return acc
    return acc, {"pairs": len(pa), "sets": k, "per fold": [round(float(hit[fold == f].mean()), 3) for f in range(folds) if bool((fold == f).any())]}


# ── C1: stay-or-move as its own decision ─────────────────────────────────────────────────────────────────────────────
def moment_back(moms, back: float = MOMENT_BACK_S) -> np.ndarray:
    """(moments,) bool: a major or medium game moment in the `back` s before the decision (m["mo"]: [(s ago, name, tier)])."""
    return np.array([any(x[2] in ("major", "medium") and 0.0 <= float(x[0]) <= back for x in (m.get("mo") or ())) for m in moms], bool)


def silent_now(moms, dec: float = 10.0) -> np.ndarray:
    """(moments,) bool: its own "music out" move is running at the decision, or drums, bass and melody are all down
    (the state fields of nn/state_in.py; a moment without them: no)."""
    out = np.zeros(len(moms), bool)
    for i, m in enumerate(moms):
        if any(r[0] == "rest" and r[1] <= dec + 1e-6 < r[2] for r in (m.get("runs") or ())):
            out[i] = True
            continue
        ln = m.get("lanes")
        if ln:
            out[i] = all(float(np.interp(dec, [p[0] for p in ln[s]], [p[1] for p in ln[s]])) <= 0.01 if ln.get(s) else False
                         for s in ("drums", "bass", "top"))
    return out


def justified_over(FK, Tb, rids, extra=None):
    """justified(), by the likely futures (nn/known.py): a reason counts when it is there in at least half of them."""
    got = [justified(F, Tb, rids, extra) for F in FK]
    if len(got) == 1:
        return got[0]
    half = lambda xs: np.mean([np.asarray(x, np.float32) for x in xs], 0) >= 0.5
    return half([J for J, _ in got]), {k: half([p[k] for _, p in got]) for k in got[0][1]}


def justified(FLG, Tb, rids, extra=None, chunk: int = 8192):
    """Is there anything at each decision that can justify a move? (numpy; wraps feedback._V)
    FLG (N, flags): feedback.flags of every training moment; Tb (R, A, cols): feedback.table of every real moment;
    rids (N,): training moment -> real moment. extra: per training moment, bool, any of "mark" / "guess" / "end" (a mark of
    that sort has a move in reach), "moment_back" (moment_back()), "silent" (silent_now()).
    -> (J (N,) bool, parts): parts[reason] (N,) bool for each of REASONS, and parts["_major"]: a major moment now that is
    still to be answered (the recall row)."""
    from . import feedback as FB
    from .conductor_net import SONG_LEEWAY
    N = len(FLG)
    extra = extra or {}
    z = np.zeros(N, bool)
    ex = lambda k: np.asarray(extra[k], bool) if extra.get(k) is not None else z
    parts = {r: np.zeros(N, bool) for r in REASONS}
    parts["_major"] = np.zeros(N, bool)
    parts[REASONS[1]], parts[REASONS[2]], parts[REASONS[3]] = ex("mark").copy(), ex("guess").copy(), ex("end").copy()
    mb, sil = ex("moment_back"), ex("silent")
    for k0 in range(0, N, chunk):
        sl = slice(k0, k0 + chunk)
        v = FB._V(FLG[sl], Tb[rids[sl]])
        c = lambda a: np.asarray(a)[:, 0]
        ans = c(v.answer_ok)
        parts[REASONS[0]][sl] = (c(v.m_major) | c(v.m_medium) | c(v.crowd8) | mb[sl]) & ans
        parts["_major"][sl] = c(v.m_major) & ans
        if FB.HELD2:                                           # 2026-12-22: only while a move on offer is still heard by its bar line
            parts["_major"][sl] &= c(((v.music | v.drop_move) & v.on_time).any(1, keepdims=True))
        parts[REASONS[4]][sl] = c(v.wrong) | (c(v.calm_now) & (c(v.now) >= FB.SKIRMISH))
        if FB.FT.ON:                                           # 2026-12-25: held is a reason for as long as it lasts; a horde part with nobody
            parts[REASONS[0]][sl] |= c(v.held_now) & c((v.dropout & (v.end_s <= v.release_s + FB.FT.LAND_S)).any(1, keepdims=True))   # fighting yet,
            parts[REASONS[4]][sl] |= ~c(v.held_now) & ~c(v.hub) & (c(v.wait) & (c(v.now) >= FB.HORDE) | c(v.contact) & (c(v.now) < FB.HORDE))   # or a first blow without one, is a misfit
            parts["_major"][sl] &= ~c(v.fits_now)              # (the music fits already: leaving it alone is the answer)
        if FB.CL.ON:                                           # 2026-12-26: a clash is near and a move on offer drops on it better than staying does
            parts[REASONS[4]][sl] |= c(v.clash_on) & c((v.music & v.times_it & (v.on_clash > v.on_clash[:, :1])).any(1, keepdims=True))
        parts[REASONS[5]][sl] = (c(v.fight_on) & (c(v.calm_in) <= RUN_INTO_S)) | (c(v.quiet) & (c(v.hot_in) <= RUN_INTO_S))
        parts[REASONS[6]][sl] = (c(v.due) >= -SONG_LEEWAY) | c(v.ending)
        out = sil[sl] | c(v.resting)
        parts[REASONS[7]][sl] = out & (~c(v.lull) | c(v.soon) | (c(v.run_hot) > 0) | c(v.fight_on) | c(v.up))
        parts[REASONS[8]][sl], parts[REASONS[9]][sl] = c(v.ahead), c(v.ran_into)
        if v.loop:                                             # 2026-12-21 pass 25: in the next couple of bars, judged by the crowd
            parts[REASONS[5]][sl] = False                      # as it arrives (12 s on, whatever the crowd: no reason any more)
            parts[REASONS[8]][sl] = c(v.need_now | v.swap_far)
        parts[REASONS[10]][sl] = c(v.hub & v.hub_bad_now)
    J = np.zeros(N, bool)
    for r in REASONS:
        J |= parts[r]
    return J, parts


def go_target(Pr, moves, J, leave, margin: float = 1e-4, rule_mask: bool = False):
    """The yes / no "move now" target and the moves the "which move" target runs over.
    Pr (N, A): the rule points of every row (your points, marks, guesses, mission-end marks; nothing of the judge);
    moves (N, A) bool: the real moves (not keep, not a "stays" slot; while a move runs only what can go on top of it);
    J (N,) bool: something justifies a move; leave (N,) bool: a "leave it" stretch (keep is what the mark asks for).
    -> ygo (N,) bool = J and the rules favour some move over staying by more than `margin` and not leave;
       allowed (N, A) bool = moves, with rule_mask only those the rules do not rank below keep (a decision where that
       leaves none: all its moves)."""
    Pk = Pr[:, :1]
    Pm = Pr.masked_fill(~moves, float("-inf")).amax(1)
    ygo = J & (Pm > Pk[:, 0] + margin) & ~leave & moves.any(1)
    allowed = (moves & (Pr >= Pk - margin)) if rule_mask else moves.clone()
    none = ~allowed.any(1)
    if bool(none.any()):
        allowed[none] = moves[none]
    return ygo, allowed


def which_target(S, allowed, T: float = 1.0):
    """The "which move" target: softmax(T x the teachers' scores) over the allowed moves. Keep, "stays" slots and
    rule-banned rows get exactly 0. A decision with no move at all gets an all-zero row (it is never asked which).
    -> (tgt (N, A), best_move (N,): the best allowed move, 0 where there is none)."""
    import torch
    has = allowed.any(1)
    x = (S * T).masked_fill(~allowed, float("-inf"))
    x[~has] = 0.0
    tgt = torch.softmax(x, 1) * has[:, None].to(S.dtype)
    best = torch.where(has, x.argmax(1), torch.zeros_like(x[:, 0], dtype=torch.long))
    return tgt, best


def composite_pick(sc, go, nomove) -> np.ndarray:
    """What is played: move now (logit > 0)? then the best-scored move, else keep (row 0). The net's own two outputs, or
    the teachers' (go = +1 / -1). sc (n, A) scores, go (n,) logits, nomove (n, A) bool: keep and the "stays" slots."""
    sc = np.array(_np(sc), np.float64)
    go, nomove = _np(go), _np(nomove).astype(bool)
    sc[nomove] = -np.inf
    has = ~nomove.all(1)
    return np.where((go > 0) & has, sc.argmax(1), 0).astype(np.int64)


def which_loss(lo, tgt, nomove):
    """Cross-entropy of the score output against the "which move" target, over the moves only (mean over decisions)."""
    import torch
    return -(tgt * torch.log_softmax(lo.masked_fill(nomove, -1e4), 1)).sum(1).mean()


def go_loss(ml, y, w=None):
    """Binary cross-entropy of the move-now output (a logit) against the yes / no target; w: weights per decision."""
    import torch
    l = torch.nn.functional.binary_cross_entropy_with_logits(ml, y, reduction="none")
    return l.mean() if w is None else (l * w).sum() / w.sum().clamp_min(1e-9)


def kl_which(lo, tgt, nomove=None):
    """Per decision: KL(target || net) of the "which move" output = cross-entropy minus the target's own entropy. 0 = the
    net says exactly what the teachers say. nomove (n, A): rows left out of the net's softmax (None: none, the old target)."""
    import torch
    if nomove is not None:
        lo = lo.masked_fill(nomove, -1e4)
    ce = -(tgt * torch.log_softmax(lo, 1)).sum(1)
    ent = -(tgt * torch.log(tgt.clamp_min(1e-30))).sum(1)
    return ce - ent


def kl_go(ml, y):
    """Per decision: the move-now output against a yes / no target (hard labels: the KL is the cross-entropy)."""
    import torch
    return torch.nn.functional.binary_cross_entropy_with_logits(ml, y.to(ml.dtype), reduction="none")


def auc(score, y) -> float | None:
    """Area under the curve of score (n,) against yes / no y (n,), on the tensors' device (ranks; ties by order)."""
    import torch
    y = y.bool()
    n1, n0 = int(y.sum()), int((~y).sum())
    if not n1 or not n0:
        return None
    rk = torch.empty(len(score), device=score.device, dtype=torch.float64)
    rk[score.argsort()] = torch.arange(1, len(score) + 1, device=score.device, dtype=torch.float64)
    return float((rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def regret(S, pick, real_rows, device=None) -> dict:
    """How much worse than the teachers' best the pick is, in units of the decision's own spread:
    (max over the real rows of S - S[pick]) / (std of S over the real rows). Real rows = not a "stays" slot (their -1e4
    made the old "within 10 % of best" always true). A pick on a row that is not real counts as the worst real move."""
    import torch
    S, real = _t(S, device, torch.float32), _t(real_rows, device, torch.bool)
    pick = _t(pick, S.device, torch.long)
    cnt = real.sum(1)
    use = cnt >= 2
    rf = real.float()
    mean = (S * rf).sum(1) / cnt.clamp_min(1)
    sd = ((((S - mean[:, None]) ** 2) * rf).sum(1) / (cnt - 1).clamp_min(1)).sqrt()
    mx = S.masked_fill(~real, float("-inf")).amax(1)
    mn = S.masked_fill(~real, float("inf")).amin(1)
    on = real.gather(1, pick[:, None])[:, 0]
    got = torch.where(on, S.gather(1, pick[:, None])[:, 0], mn)
    use = use & (sd > 1e-9)
    if not bool(use.any()):
        return {"decisions": 0}
    r = ((mx - got) / sd.clamp_min(1e-9))[use]
    q = torch.quantile(r, torch.tensor([0.5, 0.9], device=r.device))
    return {"decisions": int(use.sum()), "mean": round(float(r.mean()), 3), "median": round(float(q[0]), 3), "p90": round(float(q[1]), 3),
            "at zero (share)": round(float((r <= 1e-6).float().mean()), 3),
            "picked an empty slot (share)": round(float((~on[use]).float().mean()), 4)}


def go_report(parts: dict, J, ygo, rules_move, leave, idx=None) -> dict:
    """The move-now target in numbers (numpy, (N,) bool each; idx: the decisions to count, e.g. the real ones).
    rules_move: the rule points favour some move over staying."""
    q = slice(None) if idx is None else idx
    J, y, rm, lv = (np.asarray(a, bool)[q] for a in (J, ygo, rules_move, leave))
    f = lambda a: round(float(np.mean(a)), 4) if len(a) else None
    mj = np.asarray(parts["_major"], bool)[q]
    return {"decisions": int(len(y)), "says yes (share)": f(y), "something justifies a move (share)": f(J),
            "by reason: share of decisions, and of those where the rules then favour a move": {
                r: [f(np.asarray(parts[r], bool)[q]), f(y[np.asarray(parts[r], bool)[q]])] for r in REASONS},
            "justified but the rules say stay (share)": f(J & ~rm & ~lv),
            "the rules favour a move with no reason (share)": f(~J & rm),
            "a 'leave it' stretch (share)": f(lv),
            "yes on major moments (share, moments)": [f(y[mj]), int(mj.sum())]}


# ── C3: the exam's rows as tensors ───────────────────────────────────────────────────────────────────────────────────
def points_t(F, T, empty, device=None, dtype=None, chunk: int = 8192) -> dict:
    """Every rule point in force at these decisions, as tensors (numpy feedback._V underneath):
      names, w, l (P,): the points and their win / loss weights (CONDUCTOR_FB_X applied, as feedback.score does);
      when0 (P, n) bool: the point is about this decision (as feedback.exam reads it);
      ws, ls (P, n, A): when x win, when x lose (0..1) - the rows feedback.score adds up;
      pen (n, A): "breaking off a song that has hardly begun" (feedback.score's last line), before its 2 x scale.
    F (n, flags), T (n, A, cols), empty (n, A) bool."""
    import torch
    from . import feedback as FB
    dev = _dev(device)
    dtype = dtype or torch.float32                           # (half precision would move values across the exam's 0.5 line)
    n, A = T.shape[:2]
    names = w = l = None
    W0, WS, LS, PEN = [], [], [], []
    fx = [x.split("=") for x in os.environ.get("CONDUCTOR_FB_X", "").split(";") if "=" in x]
    for k0 in range(0, n, chunk):
        v = FB._V(F[k0:k0 + chunk], T[k0:k0 + chunk])
        pts = FB.active_points(v)
        if names is None:
            names, w, l = [p[0] for p in pts], [float(p[3]) for p in pts], [float(p[4]) for p in pts]
            for i, nm in enumerate(names):
                for pre_, mul_ in fx:
                    if nm.startswith(pre_.strip()):
                        w[i], l[i] = w[i] * float(mul_), l[i] * float(mul_)
                if FB.HITS and nm == "no layer on top of the last one":     # (as feedback.score; missing here until 2026-12-22)
                    l[i] *= FB.HITS_X
        nn_ = len(F[k0:k0 + chunk])
        full = lambda a: np.broadcast_to(np.asarray(a, np.float32), (nn_, A))
        w0, ws, ls = [], [], []
        for _, _, fn, _, _ in pts:
            when, win, lose = fn(v)
            wh = full(when)
            w0.append(np.asarray(when)[:, 0].astype(bool))
            ws.append(wh * full(win))
            ls.append(wh * full(lose))
        W0.append(torch.as_tensor(np.stack(w0), device=dev))
        WS.append(torch.as_tensor(np.stack(ws), device=dev).to(dtype))
        LS.append(torch.as_tensor(np.stack(ls), device=dev).to(dtype))
        pen = FB.begun_pen(v, empty[k0:k0 + chunk])           # (2026-12-20: one definition, feedback.begun_pen)
        PEN.append(torch.as_tensor(np.asarray(pen, np.float32), device=dev).to(dtype))
    return {"names": names, "w": torch.tensor(w, device=dev), "l": torch.tensor(l, device=dev), "when0": torch.cat(W0, 1),
            "ws": torch.cat(WS, 1), "ls": torch.cat(LS, 1), "pen": torch.cat(PEN, 0),
            "empty": torch.as_tensor(np.asarray(empty, bool), device=dev)}


def rules_t(P: dict, scale: float, x=None):
    """feedback.score's (n, A) from points_t's tensors (x (P,): a multiplier per point, None = 1)."""
    import torch
    w, l = (P["w"], P["l"]) if x is None else (P["w"] * x, P["l"] * x)
    ok = (~P["empty"]).float()
    S = (torch.einsum("p,pna->na", w.float(), P["ws"].float()) - torch.einsum("p,pna->na", l.float(), P["ls"].float())) * ok * scale
    return S - P["pen"].float() * 2 * scale


def exam_t(WHEN, WINv, LOSEv, pick, empty=None, names=None):
    """feedback.exam on tensors: per point, how often it comes up, how often the pick is a losing move, how often it is a
    winning one where a winning move was on offer. WHEN (P, n) bool, WINv / LOSEv (P, n, A) (counted from 0.5 up),
    pick (n,) long, empty (n, A) bool. Also, per point: at how many of its moments some row on offer (staying included)
    keeps the rule ("could be kept"), and how often the pick breaks it there (KEPT).
    -> {name (or index): {"moments", "wrong", "right when it could", "wrong n",
    "could", "right n"}}."""
    win, lose = WINv >= 0.5, LOSEv >= 0.5
    if empty is not None:
        win, lose = win & ~empty[None], lose & ~empty[None]
    P_, n = WHEN.shape
    idx = pick.long()[None, :, None].expand(P_, n, 1)
    lp, wp = lose.gather(2, idx)[..., 0], win.gather(2, idx)[..., 0]
    can = WHEN & win.any(2)
    free = ~lose if empty is None else ~lose & ~empty[None]      # rows on offer that keep the rule
    kept = WHEN & free.any(2)                                    # ... the moments where there is one
    mo, wr, cn, rt = WHEN.sum(1), (lp & WHEN).sum(1), can.sum(1), (wp & can).sum(1)
    kn, kw = kept.sum(1), (lp & kept).sum(1)
    out = {}
    for i in range(P_):
        m_, c_, k_ = int(mo[i]), int(cn[i]), int(kn[i])
        out[names[i] if names is not None else i] = {
            "moments": m_, "wrong": round(int(wr[i]) / m_, 3) if m_ else None,
            "right when it could": round(int(rt[i]) / c_, 3) if c_ else None, "wrong n": int(wr[i]), "could": c_, "right n": int(rt[i]),
            KEPT: round(int(kw[i]) / k_, 3) if k_ else None, "could be kept": k_, "cannot be kept (every move breaks it)": m_ - k_}
    return out


# ── C3: silence as a share of time ───────────────────────────────────────────────────────────────────────────────────
class Grid:
    """Every replayed stretch of the recordings laid end to end on one line of SIL_STEP-second cells (a spare cell
    between two stretches), so "how much of the time" is one scatter and one running sum on the graphics card."""
    def __init__(self, stretches, step: float = SIL_STEP):
        """stretches: [(recording, t first, t last)] in the order training has them (selftrain.missions)."""
        self.step = float(step)
        self.rec = [s[0] for s in stretches]
        self.t0 = np.array([float(s[1]) for s in stretches], np.float64)
        self.t1 = np.array([float(s[2]) for s in stretches], np.float64)
        self.n = np.maximum(1, np.ceil((self.t1 - self.t0) / self.step).astype(np.int64))
        self.off = np.concatenate([[0], np.cumsum(self.n + 1)[:-1]]).astype(np.int64) if len(self.n) else np.zeros(0, np.int64)
        self.total = int((self.n + 1).sum()) if len(self.n) else 0
        self.by_rec = {}
        for i, r in enumerate(self.rec):
            self.by_rec.setdefault(r, []).append(i)

    def stretch(self, recs, t) -> np.ndarray:
        """The stretch each (recording, game time) lies in; -1 = none."""
        out = np.full(len(recs), -1, np.int64)
        for j, (r, x) in enumerate(zip(recs, t)):
            for i in self.by_rec.get(r, ()):
                if self.t0[i] - 1e-6 <= x <= self.t1[i] + 1e-6:
                    out[j] = i
                    break
        return out

    def cell(self, st, t) -> np.ndarray:
        """Cell of game time t inside stretch st (arrays; any shape that broadcasts), clipped to the stretch (its spare
        cell included, so an interval ends there at the latest). st = -1 -> cell 0 of the line twice over: adds nothing."""
        st = np.asarray(st, np.int64)
        s = np.clip(st, 0, max(0, len(self.n) - 1))
        k = np.floor((np.asarray(t, np.float64) - self.t0[s]) / self.step + 1e-9).astype(np.int64)
        return np.where(st >= 0, self.off[s] + np.clip(k, 0, self.n[s]), 0)

    def mask(self, spans: dict) -> np.ndarray:
        """(total,) bool: the cells inside any of {recording: [(a, b)]} (game times)."""
        out = np.zeros(self.total, bool)
        for r, ab in (spans or {}).items():
            for i in self.by_rec.get(r, ()):
                for a, b in ab:
                    if b < self.t0[i] or a > self.t1[i]:
                        continue
                    k0 = int(self.cell(i, max(a, self.t0[i])))
                    k1 = int(self.cell(i, min(b, self.t1[i])))
                    out[k0:max(k1, k0 + 1) if b > a else k0] = True
        return out


def lull_cells(grid: Grid, near_of, device=None, near_max: float = LULL_NEAR, back_s: float = LULL_S):
    """(total,) bool tensor: a real lull at each cell: `near_max` enemies near or fewer for the last `back_s` s and no
    boss. near_of(i) -> (t, near, boss) arrays of stretch i (the replayed rows). The start of a stretch has no past:
    it counts as empty."""
    import torch
    dev = _dev(device)
    K, L = len(grid.n), int(grid.n.max()) + 1 if len(grid.n) else 1
    near = np.zeros((K, L), np.float32)
    boss = np.zeros((K, L), bool)
    for i in range(K):
        t, nr, bs = near_of(i)
        x = grid.t0[i] + (np.arange(grid.n[i] + 1) + 0.5) * grid.step
        if len(t):
            near[i, :grid.n[i] + 1] = np.interp(x, t, nr)
            boss[i, :grid.n[i] + 1] = np.asarray(bs, bool)[np.clip(np.searchsorted(t, x, side="right") - 1, 0, len(t) - 1)]
    k = max(1, int(round(back_s / grid.step)))
    hot = torch.as_tensor((near > near_max) | boss, device=dev).float()
    was = torch.nn.functional.max_pool1d(torch.nn.functional.pad(hot[:, None], (k - 1, 0)), k, 1)[:, 0] > 0      # in the last back_s s
    out = torch.zeros(grid.total, dtype=torch.bool, device=dev)
    for i in range(K):
        out[int(grid.off[i]):int(grid.off[i]) + int(grid.n[i]) + 1] = ~was[i, :int(grid.n[i]) + 1]
    return out


def _cover(total: int, a, b):
    """(..., total) bool: the cells inside any interval [a, b) (cells; overlaps count once)."""
    import torch
    d = torch.zeros(*a.shape[:-1], total + 1, device=a.device, dtype=torch.int32)
    one = torch.ones_like(a, dtype=torch.int32)
    d.scatter_add_(-1, a.clamp(0, total), one)
    d.scatter_add_(-1, b.clamp(0, total), -one)
    return d.cumsum(-1)[..., :total] > 0


def silence_share(total: int, dec_a, dec_b, rest_a, rest_b, excl=None) -> dict:
    """Share of the time all music is out. All arguments are cells on one Grid line, on one device:
    dec_a, dec_b (n,): the cells each decision stands for (from it to the next one);
    rest_a, rest_b (..., k): the cells each chosen silence covers (a == b: none);
    excl (total,) bool: cells that do not count (a marked no-music stretch, the mission end, a real lull ...).
    -> {"share" (..., ) tensor, "silent cells", "cells"}: silent cells that count / decision cells that count."""
    held = _cover(total, dec_a, dec_b)
    if excl is not None:
        held = held & ~excl
    sil = _cover(total, rest_a, rest_b) & held
    den = held.sum(-1)
    num = sil.sum(-1)
    return {"share": num.float() / den.clamp_min(1).float(), "silent cells": num, "cells": den}


def silence_inputs(grid: Grid, moms, cands, Tb, emp, dec: float, every_s: float, device=None) -> dict:
    """What silence_share needs of these decisions (real moments, each with its moves and their feedback.table rows):
    dec_a, dec_b (n,): the cells each decision stands for; rest_a, rest_b (n, A): the cells every "music out" move on
    offer would keep silent (0, 0 on every other row; a music-out move is silent from its first layer's t0 to its t1, as
    mark_reward.kinds_of reads it); run_a, run_b (n,): the cells its own running "music out" move keeps silent until the
    next decision (a moment with the state of nn/state_in.py); ends_run (n, A) bool: the rows that end a running silence
    (music back, a song change, an in-song move: music plays again; a layer or a remix on top does not)."""
    import torch
    from . import feedback as FB
    dev = _dev(device)
    C = FB.C
    n, A = Tb.shape[:2]
    recs = [m["src"].split("@")[0] for m in moms]
    tg = np.array([float(m.get("tg", -1e9)) for m in moms], np.float64)
    st = grid.stretch(recs, tg)
    isr = (Tb[..., C["music out"]] > 0.5) & ~np.asarray(emp, bool)
    isr[:, 0] = False
    t0 = np.zeros((n, A), np.float64)
    t1 = np.zeros((n, A), np.float64)
    run_end = np.zeros(n, np.float64)
    for i, j in zip(*np.nonzero(isr)):
        c = cands[i][j]
        lay = ((c[2] or {}).get("layers") or [{}])[0] if isinstance(c[2], dict) else {}
        t0[i, j], t1[i, j] = float(lay.get("t0", c[4])), float(lay.get("t1", c[4]))
    for i, m in enumerate(moms):
        r = next((r for r in (m.get("runs") or ()) if r[0] == "rest" and r[1] <= dec + 1e-6 < r[2]), None)
        if r is not None:
            run_end[i] = min(float(r[2]) - dec, every_s)
    ra = np.where(isr, grid.cell(st[:, None], tg[:, None] + (t0 - dec)), 0)
    rb = np.where(isr, grid.cell(st[:, None], tg[:, None] + (t1 - dec)), 0)
    has_run = run_end > 0
    ends = (Tb[..., C["song change"]] > 0.5) | (Tb[..., C["in-song"]] > 0.5)
    if "music back" in C:
        ends = ends | (Tb[..., C["music back"]] > 0.5)
    T = lambda a: torch.as_tensor(a, device=dev)
    return {"total": grid.total, "dec_a": T(grid.cell(st, tg)), "dec_b": T(grid.cell(st, tg + every_s)),
            "rest_a": T(ra), "rest_b": T(rb), "is_rest": T(isr), "ends_run": T(ends & ~np.asarray(emp, bool)),
            "run_a": T(np.where(has_run, grid.cell(st, tg), 0)), "run_b": T(np.where(has_run, grid.cell(st, tg + run_end), 0)),
            "placed": T(st >= 0), "in a stretch": int((st >= 0).sum())}


def silence_of_pick(sil: dict, pick, excl=None, ends_run=None) -> dict:
    """silence_share for one pick per decision (pick (n,) long): the "music out" moves it chooses, plus its own running
    silence where the pick does not end it (ends_run (n, A) bool: the rows that bring the music back)."""
    import torch
    pick = pick.long()
    ra = sil["rest_a"].gather(1, pick[:, None])[:, 0]
    rb = sil["rest_b"].gather(1, pick[:, None])[:, 0]
    go_on = torch.ones_like(pick, dtype=torch.bool) if ends_run is None else ~ends_run.gather(1, pick[:, None])[:, 0]
    a = torch.cat([ra, torch.where(go_on, sil["run_a"], torch.zeros_like(ra))])
    b = torch.cat([rb, torch.where(go_on, sil["run_b"], torch.zeros_like(rb))])
    return silence_share(sil["total"], sil["dec_a"], sil["dec_b"], a, b, excl)


def asked_silence(sil: dict, excl_literal, pick):
    """(..., n) bool: the decision lies in a marked no-music stretch or the mission end, or the "music out" move it picks
    starts in one (excl_literal (cells,) bool; pick (..., n) long). There a silence with a crowd on its way is what the
    user's own mark asks for ("no music means no music"), so the crowd row does not count it. Measured 2026-12-19 on
    9,000 real decisions of the unseen missions: the only 5 silences into a crowd that the rules do not rank below
    staying are all of this kind (a mark's +2.8 .. +4.5 against the rules' -2.5 .. -3.9)."""
    pick = pick.long()
    lead = pick.shape[:-1]
    g = lambda a: a.expand(*lead, *a.shape).gather(-1, pick[..., None])[..., 0]
    ra, isr = g(sil["rest_a"]), g(sil["is_rest"])
    return sil["placed"] & (excl_literal[sil["dec_a"]] | (isr & excl_literal[ra]))


# ── C3 / A5: the teacher's exam and its pass marks ───────────────────────────────────────────────────────────────────
def teacher_exam(F, T, empty, pick, *, ygo=None, major=None, sil=None, excl=None, excl_literal=None, ends_run=None,
                 device=None, P=None) -> dict:
    """One column of the exam: the rule points (as feedback.exam) and the rows that are not points.
    F (n, flags), T (n, A, cols), empty (n, A): the decisions (numpy); pick (n,): what is played at each (numpy / tensor).
    ygo (n,) bool: "move now" at each decision (the teachers' target, or the net's output > 0); None: a move was picked.
    major (n,) bool: a major moment still to be answered; sil: silence_inputs(); excl / excl_literal (cells,) bool
    tensors: where silence is not counted (the binding measure / the plan's wording); P: points_t() if already built.
    The crowd row (silence chosen with a crowd arriving) leaves out the silences the user's own mark or the mission end
    asks for (asked_silence), when sil and excl_literal are given.
    -> {"points": {...}, "rows": {...}}."""
    import torch
    dev = _dev(device)
    pick_n = _np(pick).astype(np.int64)
    FK = F if isinstance(F, list) else [F]                    # 2026-12-27 (nn/known.py): one flag table per likely future
    P = P or points_t(FK[0], T, empty, dev)
    pk = torch.as_tensor(pick_n, device=dev)
    if len(FK) > 1:
        from . import feedback as FB
        pts = FB.exam_over(FK, T, _np(empty).astype(bool), pick_n)
    else:
        pts = exam_t(P["when0"], P["ws"], P["ls"], pk, P["empty"], P["names"])
    n = len(pick_n)
    rows = {ROW_KEEP: {"moments": n, "share": round(float((pick_n == 0).mean()), 4) if n else None}}
    if B_CROWD_POINT in pts:
        rows[ROW_CROWD] = {"moments": pts[B_CROWD_POINT]["moments"], "count": pts[B_CROWD_POINT]["wrong n"]}
        if sil is not None and excl_literal is not None:        # not where the user's own mark (or the mission end) asks for it
            p_ = P["names"].index(B_CROWD_POINT)
            hit = ((P["ls"][p_] >= 0.5) & ~P["empty"]).gather(1, pk[:, None])[:, 0] & P["when0"][p_]
            own = asked_silence(sil, excl_literal, pk)
            rows[ROW_CROWD] = {"moments": pts[B_CROWD_POINT]["moments"], "count": int((hit & ~own).sum()),
                               "in a marked no-music stretch or the mission end (not counted)": int((hit & own).sum())}
    if sil is not None:
        for name, ex in ((ROW_SILENCE, excl), (ROW_SIL_LITERAL, excl_literal)):
            if ex is not None:
                s = silence_of_pick(sil, pk, ex, ends_run)
                rows[name] = {"moments": n, "share": round(float(s["share"]), 4), "silent s": round(float(s["silent cells"]) * SIL_STEP, 1),
                              "counted s": round(float(s["cells"]) * SIL_STEP, 1)}
    if major is not None:
        mj = np.asarray(major, bool)
        yes = (pick_n != 0) if ygo is None else np.asarray(_np(ygo), bool)
        rows[ROW_GO_MAJOR] = {"moments": int(mj.sum()), "share": round(float(yes[mj].mean()), 4) if mj.any() else None}
    return {"points": pts, "rows": rows}


def _row(exam: dict, name: str):
    return (exam.get("points") or {}).get(name) or (exam.get("rows") or {}).get(name)


def _judged_on(r: dict, field: str) -> int:
    """How many moments a pass mark's number stands on (KEPT: the moments where the rule can be kept)."""
    if field == LIKELY:
        return int(r.get("likely") or 0)
    if field == "right when it could" and os.environ.get("CONDUCTOR_KNOWN", "0") == "1":   # (its moments can be nearly every decision)
        return int(r.get("could") or 0)
    return int((r.get("could be kept") if field == KEPT else r.get("moments")) or 0)


def teacher_passes(exam: dict):
    """(ok, [failed rows]) of a teacher_exam against PASS_MARKS. A row with fewer than MIN_ROWS moments is reported, not
    judged; a row that could not be measured at all fails (the teacher is not known to keep that rule)."""
    bad = []
    for name, field, op, lim in PASS_MARKS:
        r = _row(exam, name)
        if r is None or r.get(field) is None and _judged_on(r, field) >= MIN_ROWS:
            bad.append({"row": name, "limit": f"{field} {op} {lim:g}", "value": None, "why": "not measured"})
            continue
        if _judged_on(r, field) < MIN_ROWS:
            continue
        v = float(r[field])
        good = v <= lim + 1e-9 if op == "<=" else v >= lim - 1e-9 if op == ">=" else abs(v - lim) < 1e-9
        if not good:
            bad.append({"row": name, "limit": f"{field} {op} {lim:g}", "value": v, "moments": _judged_on(r, field)})
    return not bad, bad


def pass_table(exam: dict) -> list:
    """The pass marks as lines to print: each row, its value, its limit, and whether it is judged."""
    out = []
    for name, field, op, lim in PASS_MARKS:
        r = _row(exam, name)
        v = None if r is None else r.get(field)
        n = 0 if r is None else _judged_on(r, field)
        ok = "not measured" if v is None and (r is None or n >= MIN_ROWS) else "too few moments, not judged" if n < MIN_ROWS else \
            "ok" if (v <= lim + 1e-9 if op == "<=" else v >= lim - 1e-9 if op == ">=" else abs(v - lim) < 1e-9) else "FAILS"
        out.append(f"{name} | {field} {v if v is not None else '-'} (must be {op} {lim:g}) | {n} moments | {ok}")
    return out


def net_within(exam_net: dict, exam_teacher: dict, points: float = WITHIN):
    """(ok, [rows]) : on every rule point with MIN_ROWS moments or more the net's pick loses at most `points` more often
    than the teachers' and wins at most `points` less often where it could; and it keeps playing within `points` of them."""
    bad = []
    pn, pt = exam_net.get("points") or {}, exam_teacher.get("points") or {}
    for name, t in pt.items():
        nrow = pn.get(name)
        if nrow is None or (t.get("moments") or 0) < MIN_ROWS:
            continue
        if t.get("wrong") is not None and nrow.get("wrong") is not None and nrow["wrong"] > t["wrong"] + points + 1e-9:
            bad.append({"row": name, "what": "wrong", "net": nrow["wrong"], "teachers": t["wrong"], "moments": t["moments"]})
        if t.get("right when it could") is not None and nrow.get("right when it could") is not None and (t.get("could") or MIN_ROWS) >= MIN_ROWS \
                and nrow["right when it could"] < t["right when it could"] - points - 1e-9:
            bad.append({"row": name, "what": "right when it could", "net": nrow["right when it could"],
                        "teachers": t["right when it could"], "moments": t["moments"]})
    kn, kt = _row(exam_net, ROW_KEEP), _row(exam_teacher, ROW_KEEP)
    if kn and kt and kn.get("share") is not None and kt.get("share") is not None and (kt.get("moments") or 0) >= MIN_ROWS \
            and abs(kn["share"] - kt["share"]) > points + 1e-9:
        bad.append({"row": ROW_KEEP, "what": "share", "net": kn["share"], "teachers": kt["share"], "moments": kt["moments"]})
    return not bad, bad


def net_vs_teacher(F, T, empty, pick_net, pick_teacher, points: float = WITHIN, device=None, **kw) -> dict:
    """C3b: both columns on the same decisions, and whether the net is within `points` of its teachers on every row."""
    P = points_t(F[0] if isinstance(F, list) else F, T, empty, _dev(device))
    en = teacher_exam(F, T, empty, pick_net, device=device, P=P, **kw)
    et = teacher_exam(F, T, empty, pick_teacher, device=device, P=P, **kw)
    ok, bad = net_within(en, et, points)
    return {"decisions": int(len(_np(pick_net))), "within": points, "fits": bool(ok), "rows that do not fit": bad, "this net": en, "the teachers": et}


# ── C4: the marks on the made-up copies ──────────────────────────────────────────────────────────────────────────────
def copy_warps(n_real: int, copies: int, seed: int, srcs=None) -> list:
    """[(time warp r, shift in ticks, crowd scale)] of every made-up copy, in selftrain.augment's order (each real
    moment's copies after it): augment's own draws replayed with the same seed (as foresee.for_moments does).
    srcs: the copies' "src" texts, in that order; each replayed pair must be the one printed there (augment changed
    otherwise) or this raises."""
    import re
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_real):
        for _ in range(copies):
            r = float(np.exp(rng.uniform(np.log(0.7), np.log(1.4))))
            sh = int(rng.integers(-3, 4))
            sc, _, _ = rng.uniform(0.5, 1.7), rng.uniform(0.5, 1.8), rng.uniform(0.6, 1.5)
            out.append((r, sh, float(sc)))
    if srcs is not None:
        if len(srcs) != len(out):
            raise ValueError(f"copy_warps: {len(srcs)} copies, {len(out)} replayed")
        for k, (s, (r, sh, sc)) in enumerate(zip(srcs, out)):
            q = re.search(r"\(made-up x([0-9.]+) crowd x([0-9.]+)\)", s)
            if q is None or q.group(1) != f"{r:.2f}" or q.group(2) != f"{sc:.1f}":
                raise ValueError(f"copy_warps: copy {k} is {s!r}, replayed x{r:.2f} crowd x{sc:.1f} (selftrain.augment draws differently now)")
    return out


def set_warps(moms, copies: int, seed: int = 1) -> int:
    """m["warp"] = (r, shift ticks, crowd scale) on every made-up copy of `moms` (augment's output: each real moment, then
    its copies). Returns how many were set. Raises if the replay does not match the copies."""
    idx = [i for i, m in enumerate(moms) if m.get("aug")]
    n_real = len(moms) - len(idx)
    if not idx:
        return 0
    if len(idx) != n_real * copies:
        raise ValueError(f"set_warps: {len(idx)} copies of {n_real} moments is not {copies} each")
    for i, w in zip(idx, copy_warps(n_real, copies, seed, [moms[i]["src"] for i in idx])):
        moms[i]["warp"] = w
    return len(idx)


def mark_copies(MR, real, moms, cands, Tb, dec: float, rec_marks: dict):
    """The user's marks on the made-up copies of the decisions in a marked stretch (C4).
    A copy plays its real moment's moves under a warped game clock; with m["warp"] on it mark_reward.score places every
    move's arrival at the game time the copy's clock gives it. -> (idx: the copies' places in `moms`, ms (len(idx), A):
    their mark scores, n: mark_reward.score's count)."""
    tu = {r: [(t0, t1) for _, t0, t1, _ in MR.stretches(ms)] for r, ms in rec_marks.items()}
    idx = []
    for i, m in enumerate(moms):
        if not m.get("aug") or m.get("warp") is None:
            continue
        tg = float(m.get("tg", -1e9))
        if any(a <= tg <= b for a, b in tu.get(m["src"].split("@")[0], ())):
            idx.append(i)
    if not idx:
        return np.zeros(0, np.int64), np.zeros((0, Tb.shape[1]), np.float32), {}
    rr = [moms[i]["rid"] for i in idx]
    cp = [dict(real[r], aug=False, warp=tuple(moms[i]["warp"])) for i, r in zip(idx, rr)]
    S, n = MR.score(cp, [cands[r] for r in rr], Tb[np.array(rr)], dec, rec_marks)
    return np.array(idx, np.int64), S, n


def split_mask(MR, moms, rec_marks: dict) -> np.ndarray:
    """(moments,) bool: the decision lies in the share of a marked stretch whose marks are kept unseen (from the split to
    the stretch's end), made-up copies included. With CONDUCTOR_TGT_MARK_SPLIT these never train, in any mission."""
    sp = {r: [(s, t1) for _, _, t1, s in MR.stretches(ms) if s <= t1] for r, ms in rec_marks.items()}
    out = np.zeros(len(moms), bool)
    for i, m in enumerate(moms):
        ab = sp.get(m["src"].split("@")[0])
        if ab:
            tg = float(m.get("tg", -1e9))
            out[i] = any(a <= tg <= b for a, b in ab)
    return out


# ── what conductor_net.run calls: each is tested on its own, run() only hands its own arrays to them ──────────────────
def shrink_all(V, ok, device=None, chunk: int = 4096, prior_dof: float = PRIOR_DOF):
    """shrink_judge over every training moment, in pieces on `device`, scaled so that an unshrunk reading has a spread of
    1 across the real moves (the root mean square of the unshrunk centred mean over every real row).
    V (copies, N, A): a tensor in system memory (half precision is fine); ok (N, A) bool numpy: the real rows.
    -> (ZJ (N, A) float32 numpy: the judge's term of the teachers' score, numbers for the report)."""
    import torch
    dev = _dev(device)
    N, A = int(V.shape[1]), int(V.shape[2])
    J = np.zeros((N, A), np.float32)
    ss = cnt = 0.0
    rs = []
    for k0 in range(0, N, chunk):
        o = np.asarray(ok[k0:k0 + chunk], bool)
        d = shrink_judge(V[:, k0:k0 + chunk].to(dev).float(), torch.as_tensor(o, device=dev), prior_dof, full=True)
        J[k0:k0 + chunk] = d["jhat"].cpu().numpy()
        ss += float((d["m"].double() ** 2).sum())
        cnt += float(np.count_nonzero(o))
        rs.append(d["r_dec"].float().cpu())
    sd = float(np.sqrt(ss / max(1.0, cnt)))
    Z = J / (sd + 1e-6)
    r = torch.cat(rs).numpy() if rs else np.zeros(0, np.float32)
    okb = np.asarray(ok, bool)
    info = {"judge copies": int(V.shape[0]), "prior degrees of freedom": prior_dof,
            "reliability of a decision (mean, median)": [round(float(r.mean()), 3), round(float(np.median(r)), 3)] if len(r) else None,
            "decisions the copies cannot tell apart at all (share)": round(float((r <= 0).mean()), 4) if len(r) else None,
            "spread across a decision's moves, unshrunk (the unit)": round(sd, 4),
            "spread of the shrunk term in that unit": round(float(np.sqrt((Z[okb].astype(np.float64) ** 2).mean())), 3) if okb.any() else None}
    return Z, info


def two_part(S, Pr, emp_rows, J, leave, T: float, margin: float, rule_mask: bool, device=None) -> dict:
    """The two-part target of every training moment (go_target + which_target on `device`).
    S, Pr (N, A) numpy: the teachers' scores and their rule-points part; emp_rows (N, A) bool: the "stays" slots;
    J, leave (N,) bool. -> tgt (N, A) tensor on the device; nomove (N, A) bool tensor: keep and the "stays" slots (what
    the "which move" loss leaves out of the net's softmax); has_move (N,) bool tensor; best (N,) numpy: what the teachers
    play (their best allowed move where they say move, else keep = 0); best_move, ygo, rules_move (N,) numpy."""
    import torch
    dev = _dev(device)
    S_t = torch.as_tensor(np.asarray(S, np.float32), device=dev)
    Pr_t = torch.as_tensor(np.asarray(Pr, np.float32), device=dev)
    moves = ~torch.as_tensor(np.asarray(emp_rows, bool), device=dev)
    moves[:, 0] = False
    J_t = torch.as_tensor(np.asarray(J, bool), device=dev)
    lv_t = torch.as_tensor(np.asarray(leave, bool), device=dev)
    ygo, allowed = go_target(Pr_t, moves, J_t, lv_t, margin, rule_mask)
    tgt, bm = which_target(S_t, allowed, T)
    rm = moves.any(1) & (Pr_t.masked_fill(~moves, float("-inf")).amax(1) > Pr_t[:, 0] + margin)
    nm = float(moves.sum().clamp_min(1))
    return {"tgt": tgt, "nomove": ~moves, "has_move": moves.any(1), "best": torch.where(ygo, bm, torch.zeros_like(bm)).cpu().numpy(),
            "best_move": bm.cpu().numpy(), "ygo": ygo.cpu().numpy(), "rules_move": rm.cpu().numpy(),
            "moves the rules rank below staying (share of all moves)": round(float((moves & (Pr_t < Pr_t[:, :1] - margin)).sum()) / nm, 4)}


def which_weights(ov, ygo, has_move, floor: float):
    """How often each training decision comes up in the "which move" batch: its own weight (marked stretches more),
    times `floor` where the teachers say stay (1 where they say move), and never one with no move to choose from."""
    return ov * (floor + (1.0 - floor) * ygo.float()) * has_move.float()


def heldout(lo, ml, tgt, y, nomove=None, w_go: float = 1.0) -> dict:
    """The held-out numbers of one check, per output: KL (which move), KL (move now), their weighted total, and the
    cross-entropy the two-part loss itself would give ("ce"). lo (n, A), ml (n,): the net's two outputs; tgt (n, A),
    y (n,): the targets; nomove (n, A): rows outside the "which move" softmax (None: the old one-softmax target).
    With nomove the "which move" numbers are over the decisions that have a target (a move to choose from)."""
    import torch
    if nomove is None:
        kw = kl_which(lo, tgt)
        ce = -(tgt * torch.log_softmax(lo, 1)).sum(1)
    else:
        has = tgt.sum(1) > 0
        kw = kl_which(lo[has], tgt[has], nomove[has])
        ce = -(tgt[has] * torch.log_softmax(lo[has].masked_fill(nomove[has], -1e4), 1)).sum(1)
    kw_, ce_ = (float(a.mean()) if len(a) else 0.0 for a in (kw, ce))
    kg = float(kl_go(ml, y).mean()) if len(ml) else 0.0
    return {"which": kw_, "go": kg, "total": kw_ + w_go * kg, "ce": ce_ + w_go * kg}


def go_numbers(ml, ygo) -> dict:
    """The move-now output against the teachers' yes / no on the same decisions (tensors on one device)."""
    y = ygo.bool()
    yes = ml > 0
    return {"decisions": int(len(y)), "agrees with the teachers (share)": round(float((yes == y).float().mean()), 3) if len(y) else None,
            "AUC (0.5 = chance)": (lambda a: None if a is None else round(a, 3))(auc(ml.float(), y)),
            "teachers say move (share)": round(float(y.float().mean()), 3) if len(y) else None,
            "net says move (share)": round(float(yes.float().mean()), 3) if len(y) else None}


def net_pick(sc, ml, emp_rows, go: bool) -> np.ndarray:
    """What the net plays at each decision. go: its two outputs together (composite_pick); else as the exam always read
    it: the best-scored row, the "stays" slots left out."""
    emp = np.asarray(_np(emp_rows), bool)
    if go:
        nm = emp.copy()
        nm[:, 0] = True
        return composite_pick(sc, ml, nm)
    s = np.array(_np(sc), np.float64)
    s[emp] = -1e9
    return s.argmax(1).astype(np.int64)


def exam_rows(moms, va, cap: int = 12000):
    """The decisions the net is compared with its teachers on (C3b): the states its own rollouts reached (real moments
    with m["ro"], at most `cap`, evenly thinned), else the unseen missions' moments. -> (indices, what they are)."""
    ro = [i for i, m in enumerate(moms) if not m.get("aug") and m.get("ro")]
    if len(ro) >= MIN_ROWS:
        if len(ro) > cap:
            ro = [ro[k] for k in np.linspace(0, len(ro) - 1, cap).astype(int)]
        return np.array(ro, np.int64), "states its own rollouts reached"
    return np.array(va, np.int64), "unseen missions (no rollout states in this run)"


def reach_of(rids, not_aug, ms=None, rs=None, es=None, copies=None) -> dict:
    """Per training moment (N,) bool: a mark / a guess / a mission-end mark has a move in reach (some row wins by it,
    as mark_reward.decided reads it), and "leave": the user's mark asks for keep here (a "leave it" stretch, or staying
    silent inside a marked "no music" one). ms, rs, es: mark_reward.score / score_rough / mission_end.score on the real
    moments; copies: (indices, scores) of mark_copies."""
    N = len(rids)
    na = np.asarray(not_aug, bool)
    f = lambda a: (np.asarray(a) > 0).any(1)[rids] & na if a is not None else np.zeros(N, bool)
    out = {"mark": f(ms), "guess": f(rs), "end": f(es),
           "leave": (np.asarray(ms)[:, 0] > 0)[rids] & na if ms is not None else np.zeros(N, bool)}
    if copies is not None and len(copies[0]):
        ci, cs = copies
        out["mark"][ci] = (cs > 0).any(1)
        out["leave"][ci] = cs[:, 0] > 0
    return out


def marks_on_copies(MR, S, rule_x, real, moms, cands, Tb, dec: float, rec_marks: dict, rids, rule_rows, with_copies: bool) -> dict:
    """C4 in conductor_net.run, after the real moments got their marks. with_copies: the made-up copies in a marked
    stretch get theirs too (added to S in place; where a mark decides one, the rules come off as mark_reward.marks_win
    takes them off a real moment, rule_x in place). -> {"marked": (N,) bool: the decisions that come up more often in
    training (in a marked stretch training may use; the copies only with with_copies), "copies": (indices, scores) or
    None, "n": counts for the report}."""
    not_aug = np.array([not m.get("aug") for m in moms], bool)
    inside = MR.in_stretch(real, rec_marks)[rids]
    out = {"marked": inside & not_aug, "copies": None, "n": {}}
    if with_copies:
        ci, cs, n = mark_copies(MR, real, moms, cands, Tb, dec, rec_marks)
        if len(ci):
            S[ci] += cs
            won = (cs > 0).any(1)
            if MR.GOALS and won.any():
                q = ci[won]
                if MR.RULE_W != 1.0:
                    S[q] -= (1.0 - MR.RULE_W) * rule_rows(q)
                    rule_x[q] = MR.RULE_W
                if MR.OVERRIDE_ALL:
                    S[q] = cs[won]
        warped = np.array([m.get("warp") is not None for m in moms], bool)
        out["marked"] = inside & (not_aug | warped)
        out["copies"] = (ci, cs)
        out["n"] = {"made-up copies in a marked stretch": int(len(ci)), "of them with a mark in reach": int((cs > 0).any(1).sum()) if len(ci) else 0,
                    "moves rewarded": int((cs > 0).sum()), "moves penalised": int((cs < 0).sum()),
                    "as mark_reward.score counts them": {k: v for k, v in n.items() if isinstance(v, (int, float))}}
    return out


def grid_of(miss, step: float = SIL_STEP):
    """(Grid of the replayed stretches, near_of(i) -> (t, enemies near, boss) of stretch i) from selftrain.missions' rows."""
    keep = [(n, rows) for n, rows in miss if rows]
    grid = Grid([(n, rows[0]["t"], rows[-1]["t"]) for n, rows in keep], step)

    def near_of(i):
        rows = keep[i][1]
        return (np.array([r["t"] for r in rows], np.float64), np.array([float(r.get("foe20") or 0.0) for r in rows], np.float32),
                np.array([r.get("game") == "boss" or r.get("dir") == "boss" for r in rows], bool))
    return grid, near_of


def guess_silences(MR, names) -> dict:
    """{recording: [(a, b)]}: the marker's guessed "no music" stretches, for the exam only - so, unlike
    mark_reward.rough_by_recording (training), the unseen missions' guesses are read too. Otherwise as there: not the
    missions the user marked himself, not the guesses he deleted; with CONDUCTOR_FB_ROUGH_PLACES only the parts that lie
    where silence belongs."""
    import glob
    from .marks import load_marks
    own = {(m["recording"], m["mission"]) for m in load_marks()}
    out, tab = {}, None
    for p in sorted(glob.glob(os.path.join(HERE, "review", "marks_rough", "*.json"))):
        try:
            d = json.load(open(p, encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rec, mi = d.get("recording"), d.get("mission")
        if not rec or mi is None or (rec, mi) in own:
            continue
        try:
            gone = set(json.load(open(os.path.join(HERE, "review", "marks", f"{rec}_m{mi}.json"), encoding="utf-8")).get("rough_dismissed") or [])
        except (OSError, ValueError):
            gone = set()
        name = rec + ".jsonl"
        if names is not None and name not in names:
            name = next((n for n in names if MR._same_file(MR._rec_path(n), MR._rec_path(name))), None)
        if name is None:
            continue
        for m in d.get("marks") or []:
            if m.get("kind") != "nothing" or m.get("id") in gone:
                continue
            if MR.ROUGH_PLACES:
                if tab is None:
                    tab = MR._places_table(None)
                rf = rec + ".jsonl" if rec + ".jsonl" in tab else name
                out.setdefault(name, []).extend((float(x["t"]), float(x["t_end"])) for x in MR._in_places(tab, rf, int(mi), m, name))
            else:
                out.setdefault(name, []).append((float(m["t"]), float(m.get("t_end") or m["t"])))
    return out


def silence_spans(MR=None, rec_marks=None, end_tab=None, guesses=None):
    """Where silence is not counted against the teachers: ({recording: [(a, b)]} for the binding measure, the same for
    the plan's wording). Both: every marked stretch (first mark - 5 s to last mark + 5 s: the marks are the authority
    there) and every mission end (victory to the end of the results screen). The binding one also: the guessed "no
    music" places handed in (guess_silences). The real lulls are added by the caller (lull_cells)."""
    lit = {}
    for r, ms in (rec_marks or {}).items():
        lit.setdefault(r, []).extend((float(t0), float(t1)) for _, t0, t1, _ in MR.stretches(ms))
    for r, es in (end_tab or {}).items():
        lit.setdefault(r, []).extend((float(e["t_v"]), float(e["t_out"])) for e in es)
    full = {r: list(v) for r, v in lit.items()}
    for r, ab in (guesses or {}).items():
        full.setdefault(r, []).extend(ab)
    return full, lit


def preflight_exam(FLG, Tb, emp, rids, idx, moms, cands, pick, *, ygo=None, major=None, miss=None, every_s: float = 2.0,
                   dec: float = 10.0, spans=None, spans_literal=None, device=None) -> dict:
    """A5 / C3: the teachers' own pick on the decisions `idx` (real moments of missions no net trains on) against the
    pass marks. FLG (N, flags), rids (N,), pick / ygo / major (N,): per training moment; Tb, emp, cands: per real moment.
    miss: selftrain.missions' rows (None: the silence rows are left out, and so fail as "not measured").
    -> {"exam", "passes", "failed", "lines", "decisions"}."""
    import torch
    dev = _dev(device)
    idx = np.asarray(idx, np.int64)
    q = np.asarray(rids)[idx]
    sil = excl = excl_l = ends = None
    if miss is not None and len(idx):
        grid, near_of = grid_of(miss)
        sil = silence_inputs(grid, [moms[i] for i in idx], [cands[r] for r in q], Tb[q], emp[q], dec, every_s, dev)
        excl_l = torch.as_tensor(grid.mask(spans_literal or {}), device=dev)
        excl = lull_cells(grid, near_of, dev) | torch.as_tensor(grid.mask(spans or {}), device=dev)
        ends = sil["ends_run"]
    sub = lambda a: None if a is None else np.asarray(_np(a))[idx]
    ex = teacher_exam([x[idx] for x in FLG] if isinstance(FLG, list) else FLG[idx], Tb[q], emp[q], np.asarray(_np(pick))[idx], ygo=sub(ygo), major=sub(major), sil=sil, excl=excl,
                      excl_literal=excl_l, ends_run=ends, device=dev)
    ok, bad = teacher_passes(ex)
    return {"exam": ex, "passes": bool(ok), "failed": bad, "lines": pass_table(ex), "decisions": int(len(idx))}


def known_rows(FK, T, empty, chunk: int = 2048) -> list:
    """The pass marks that are rule points, and the pass 25 limits, over the likely futures: what `tune` counts per move, so
    that a pick's row is (sum of M at the pick - sum of low) / sum of den, as feedback.exam_over has it.
    -> [{"row", "op", "lim", "M" (n, A), "low" (n,), "den" (n,), "on" (n,): moments it is judged on}]"""
    import torch
    from . import feedback as FB
    empty, K = np.asarray(empty, bool), len(FK)
    lim25 = float(os.environ.get("CONDUCTOR_FB_LOOP_TEACHER_MAX", "0") or 0) if FB.LOOP else 0.0
    want = [(n_, n_, f_, o_, l_, None) for n_, f_, o_, l_ in PASS_MARKS]
    if lim25 > 0:
        for where in ("missions", "hub"):
            for n_ in FB.AHEAD_POINTS + FB.LOOP_NEW + (("the hub is always calm",) if where == "hub" else ()):
                want.append((f"pass 25, {where}: {n_}", n_, "lost", "<=", lim25, where))
    acc = {}
    for k0 in range(0, len(empty), chunk):
        E = empty[k0:k0 + chunk]
        part = {}
        for F in FK:
            v = FB._V(F[k0:k0 + chunk], T[k0:k0 + chunk])
            hub = np.asarray(v.hub)[:, 0].astype(bool)
            fns = {p_[0]: p_[2] for p_ in FB.active_points(v)}
            full = lambda x: np.broadcast_to(np.asarray(x), E.shape)
            for row, nm, field, _, _, where in want:
                if nm not in fns:
                    continue
                when, win, lose = fns[nm](v)
                w = np.asarray(when)[:, 0].astype(bool)
                if where:
                    w = w & (hub if where == "hub" else ~hub)
                win, lose = (full(win) >= 0.5) & ~E, (full(lose) >= 0.5) & ~E
                can, kept = w & win.any(1), w & (~lose & ~E).any(1)
                x = part.setdefault(row, {"win": np.zeros(E.shape, np.float32), "lost": np.zeros(E.shape, np.float32), "kept": np.zeros(E.shape, np.float32),
                                          "all": np.zeros(E.shape, np.float32), "n": np.zeros((4, len(E)), np.float32)})
                x["win"] += win & can[:, None]
                x["lost"] += lose & can[:, None]
                x["kept"] += lose & kept[:, None]
                x["all"] += lose & w[:, None]
                x["n"] += np.stack([w, can, kept, w])
        for row, x in part.items():
            acc.setdefault(row, []).append(dict(x, low={k_: np.where(E, 1e9, x[k_]).min(1) for k_ in ("lost", "kept")}, top=np.where(E, 0, x["win"]).max(1)))
    out = []
    for row, nm, field, op, lim, where in want:
        if row not in acc:
            continue
        c = lambda f_: np.concatenate([f_(x) for x in acc[row]], -1 if f_(acc[row][0]).ndim == 1 else 0)
        n_all, n_can, n_kept = (np.concatenate([x["n"][j] for x in acc[row]]) for j in (0, 1, 2))
        if field == "right when it could":
            M, low, den, on = c(lambda x: x["win"]), np.zeros(len(empty), np.float32), c(lambda x: x["top"]), n_can
        elif field == LIKELY:
            top = c(lambda x: x["top"])
            lik = (top * 2 >= K).astype(np.float32)
            M, low, den, on = c(lambda x: x["win"]) * lik[:, None], np.zeros(len(empty), np.float32), top * lik, lik * K
        elif field == KEPT:
            M, low, den, on = c(lambda x: x["kept"]), c(lambda x: x["low"]["kept"]), n_kept, n_kept
        elif field == "lost" and n_can.sum() > 0:
            M, low, den, on = c(lambda x: x["lost"]), c(lambda x: x["low"]["lost"]), n_can, n_all
        elif field == "lost":                                 # a point that only forbids
            M, low, den, on = c(lambda x: x["all"]), np.zeros(len(empty), np.float32), n_all, n_all
        else:
            continue
        t = lambda a: torch.as_tensor(np.asarray(a, np.float32))
        out.append({"row": row, "op": op, "lim": float(lim), "M": t(M), "low": t(np.where(low > 1e8, 0, low)), "den": t(den), "on": t(on / K)})
    return out


def tuner_parts(FLG, Tb, emp, rids, idx, moms, terms: dict, S0, Pr, rule_x, J, leave, major, weights: dict, *, go: bool,
                rule_mask: bool, shrink: bool, miss=None, cands=None, every_s: float = 2.0, dec: float = 10.0, spans=None,
                spans_literal=None, device=None) -> dict:
    """What `tune` needs of the held-out decisions `idx`, in system memory (conductor_net's `teacher` command saves it).
    terms: the teachers' terms per training moment, (N, A) each: "zj" (the judge's, per unit of W_JUDGE), "seam", "level",
    "react" (None: none); S0: the teachers' score before the rule points; Pr: the rule points' part; weights: W_FB,
    W_JUDGE, W_LEVEL, W_SEAM, W_REACT, GO_MARGIN as this run had them. What is not tuned (song match, stay, loop-back,
    song length; the marks) is kept as it is: "fixed" and "marks" are what is left of S0 / Pr after the tuned terms."""
    import torch
    dev = _dev(device)
    idx = np.asarray(idx, np.int64)
    q = np.asarray(rids)[idx]
    e = np.asarray(emp, bool)[q]
    FK = [np.asarray(x)[idx] for x in FLG] if isinstance(FLG, list) else [np.asarray(FLG)[idx]]
    P = points_t(FK[0], Tb[q], e, dev)
    if len(FK) > 1:                                          # 2026-12-27 (nn/known.py): the points over all the likely futures, as score_over
        for F_ in FK[1:]:
            P_ = points_t(F_, Tb[q], e, dev)
            for k_ in ("ws", "ls", "pen"):
                P[k_] += P_[k_]
            del P_
        for k_ in ("ws", "ls", "pen"):
            P[k_] /= len(FK)
    rx = np.asarray(rule_x, np.float32)[idx]
    rules1 = rules_t(P, 1.0).cpu().numpy()                    # the rule points at W_FB 1
    f32 = lambda a: np.asarray(a, np.float32)[idx]
    zj, seam, level = f32(terms["zj"]), f32(terms["seam"]), f32(terms["level"])
    react = f32(terms["react"]) if terms.get("react") is not None else np.zeros_like(zj)
    w = {k: float(v) for k, v in weights.items()}
    fixed = np.asarray(S0, np.float32)[idx] - (w["W_JUDGE"] * zj + w["W_SEAM"] * seam - w["W_LEVEL"] * level + w["W_REACT"] * react)
    marks = np.asarray(Pr, np.float32)[idx] - w["W_FB"] * rules1 * rx[:, None]
    fixed[e], marks[e] = 0.0, 0.0
    names = sorted({moms[i]["src"].split("@")[0] for i in idx})
    T = lambda a, dt=None: torch.as_tensor(np.asarray(a)) if dt is None else torch.as_tensor(np.asarray(a)).to(dt)
    out = {"go": bool(go), "rule_mask": bool(rule_mask), "shrink": bool(shrink), "weights": w, "names": list(P["names"]),
           "fb_x": os.environ.get("CONDUCTOR_FB_X", ""), "w": P["w"].cpu(), "l": P["l"].cpu(), "ws": P["ws"].cpu(), "ls": P["ls"].cpu(),
           "when0": P["when0"].cpu(), "pen": P["pen"].cpu(), "emp": T(e), "zj": T(zj), "seam": T(seam), "level": T(level),
           "react": T(react), "fixed": T(fixed), "marks": T(marks), "rule_x": T(rx),
           "J": T(np.asarray(J, bool)[idx]), "leave": T(np.asarray(leave, bool)[idx]), "major": T(np.asarray(major, bool)[idx]),
           "mission": T(np.array([names.index(moms[i]["src"].split("@")[0]) for i in idx], np.int64)), "missions": names,
           "sil": None, "excl": None, "excl_literal": None}
    if len(FK) > 1:
        out["known"] = known_rows(FK, Tb[q], e)
    if miss is not None and cands is not None and len(idx):
        grid, near_of = grid_of(miss)
        sil = silence_inputs(grid, [moms[i] for i in idx], [cands[r] for r in q], Tb[q], e, dec, every_s, dev)
        out["sil"] = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in sil.items()}
        out["excl"] = (lull_cells(grid, near_of, dev) | torch.as_tensor(grid.mask(spans or {}), device=dev)).cpu()
        out["excl_literal"] = torch.as_tensor(grid.mask(spans_literal or {}))
    return out


# ── C3: a small tuner of the teacher weights against the pass marks, on cached renders ───────────────────────────────
TUNE_POINTS = ("no flurry of moves", "leaves the music alone without a reason", "a fight doesn't run into the song's calm part",
               "a major moment gets a real move", "a long calm stretch with nobody near may rest",
               "the music comes back when enemies arrive")
if os.environ.get("CONDUCTOR_REAL_FIGHT", "0") == "1":
    TUNE_POINTS = tuple(TUNE_POINTS) + tuple(m_[0] for m_ in FIGHT_MARKS)
TUNE_ENV = {"W_FB": "CONDUCTOR_W_FB", "W_JUDGE": "CONDUCTOR_W_JUDGE", "W_LEVEL": "CONDUCTOR_W_LEVEL", "W_SEAM": "CONDUCTOR_W_SEAM",
            "W_REACT": "CONDUCTOR_W_REACT", "GO_MARGIN": "CONDUCTOR_TGT_GO_MARGIN"}


def _teach(D: dict, th: dict):
    """The teachers' pick under K weight sets at once. D: the parts on one device (float32); th: {name: (K,)}, the
    points' multipliers as th["x"] (K, P). -> (pick (K, n), ygo (K, n) bool)."""
    import torch
    k3 = lambda a: a[:, None, None]
    xw, xl = th["x"] * D["w"][None], th["x"] * D["l"][None]
    rules = (torch.einsum("kp,pna->kna", xw, D["ws"]) - torch.einsum("kp,pna->kna", xl, D["ls"])) * D["ok"][None] - 2 * D["pen"][None]
    Pr = k3(th["W_FB"]) * rules * D["rule_x"][None, :, None] + D["marks"][None]
    S = k3(th["W_JUDGE"]) * D["zj"][None] + k3(th["W_SEAM"]) * D["seam"][None] - k3(th["W_LEVEL"]) * D["level"][None] + \
        k3(th["W_REACT"]) * D["react"][None] + D["fixed"][None] + Pr
    S = S.masked_fill(D["emp"][None], -1e4)
    if not D["go"]:
        pick = S.argmax(2)
        return pick, pick != 0
    moves = D["moves"][None]
    Pk = Pr[:, :, :1]
    mg = k3(th["GO_MARGIN"])
    Pm = Pr.masked_fill(~moves, float("-inf")).amax(2)
    ygo = D["J"][None] & (Pm > Pk[:, :, 0] + mg[:, :, 0]) & ~D["leave"][None] & D["moves"].any(1)[None]
    allowed = (moves & (Pr >= Pk - mg)) if D["rule_mask"] else moves.expand_as(Pr)
    none = ~allowed.any(2, keepdim=True)
    allowed = allowed | (none & moves)
    best = S.masked_fill(~allowed, float("-inf")).argmax(2)
    return torch.where(ygo, best, torch.zeros_like(best)), ygo


def _marks_of(D: dict, pick, ygo) -> dict:
    """The pass-mark rows of K picks: {row: (value (K,), moments)}."""
    out = {}
    K, n = pick.shape
    for x in D.get("known") or []:                            # over the likely futures (known_rows)
        got = x["M"][None].expand(K, n, -1).gather(2, pick[:, :, None])[..., 0].sum(1)
        out[x["row"]] = ((got - x["low"].sum()) / x["den"].sum().clamp_min(1), int(x["on"].sum()))
    for name, field, _, _ in PASS_MARKS:
        if name in D["row"] and not D.get("known"):
            p = D["row"][name]
            w0 = D["when0"][p]
            idx = pick[:, :, None]
            if field in ("wrong", KEPT):
                hit = (D["ls"][p] >= 0.5) & D["ok_b"]
                if field == KEPT:                             # judged where some row on offer keeps the rule
                    w0 = w0 & (~hit & D["ok_b"]).any(1)
                v = (hit[None].expand(K, n, -1).gather(2, idx)[..., 0] & w0[None]).sum(1).float() / w0.sum().clamp_min(1)
                out[name] = (v, int(w0.sum()))
            else:
                win = (D["ws"][p] >= 0.5) & D["ok_b"]
                can = w0 & win.any(1)
                v = (win[None].expand(K, n, -1).gather(2, idx)[..., 0] & can[None]).sum(1).float() / can.sum().clamp_min(1)
                out[name] = (v, int(w0.sum()))
    if B_CROWD_POINT in D["row"]:
        p = D["row"][B_CROWD_POINT]
        hit = (D["ls"][p] >= 0.5) & D["ok_b"]
        w0 = D["when0"][p]
        hp = hit[None].expand(K, n, -1).gather(2, pick[:, :, None])[..., 0] & w0[None]
        if D.get("sil") is not None and D.get("excl_literal") is not None:     # as teacher_exam counts it
            hp = hp & ~asked_silence(D["sil"], D["excl_literal"], pick)
        out[ROW_CROWD] = (hp.sum(1).float(), int(w0.sum()))
    if D.get("sil") is not None:
        s = D["sil"]
        ra, rb = s["rest_a"][None].expand(K, n, -1).gather(2, pick[:, :, None])[..., 0], s["rest_b"][None].expand(K, n, -1).gather(2, pick[:, :, None])[..., 0]
        out[ROW_SILENCE] = (silence_share(s["total"], s["dec_a"], s["dec_b"], ra, rb, D.get("excl"))["share"], n)
    mj = D["major"]
    out[ROW_GO_MAJOR] = ((ygo & mj[None]).sum(1).float() / mj.sum().clamp_min(1), int(mj.sum()))
    return out


def _violation(rows: dict, K: int, device, marks=None):
    """Sum over the pass marks of how far each is missed (in points; a count: per 100 decisions it is about)."""
    import torch
    tot = torch.zeros(K, device=device)
    for name, _, op, lim in (marks or PASS_MARKS):
        if name not in rows or rows[name][1] < MIN_ROWS:
            continue
        v = rows[name][0]
        tot = tot + (torch.relu(v - lim) if op == "<=" else torch.relu(lim - v) if op == ">=" else 100.0 * v / max(1, rows[name][1]))
    return tot


def _half(parts: dict, sel, dev) -> dict:
    """The decisions `sel` (bool, one per decision of the parts) of a teacher_parts file on one device, as _teach and
    _marks_of read them."""
    f = lambda a: a.to(dev).float()
    sel = sel.cpu()
    names = list(parts["names"])
    D = {"go": bool(parts.get("go")), "rule_mask": bool(parts.get("rule_mask")), "w": f(parts["w"]), "l": f(parts["l"]),
         "ws": f(parts["ws"][:, sel]), "ls": f(parts["ls"][:, sel]), "when0": parts["when0"][:, sel].to(dev)}
    for k in ("pen", "zj", "seam", "level", "react", "fixed", "marks", "rule_x"):
        D[k] = f(parts[k][sel])
    for k in ("emp", "J", "leave", "major"):
        D[k] = parts[k][sel].to(dev)
    D["ok"], D["ok_b"] = (~D["emp"]).float(), ~D["emp"]
    D["moves"] = D["ok_b"].clone()
    D["moves"][:, 0] = False
    D["row"] = {nm: i for i, nm in enumerate(names)}
    if parts.get("known"):
        D["known"] = [dict(x, **{k: x[k][sel].to(dev) for k in ("M", "low", "den", "on")}) for x in parts["known"]]
    if parts.get("sil") is not None:
        s = parts["sil"]
        D["sil"] = {"total": int(s["total"]), **{k: s[k][sel].to(dev) for k in ("dec_a", "dec_b", "rest_a", "rest_b", "is_rest", "placed")}}
        D["excl"] = parts["excl"].to(dev) if parts.get("excl") is not None else None
        D["excl_literal"] = parts["excl_literal"].to(dev) if parts.get("excl_literal") is not None else None
    return D


def _theta(parts: dict, dims, Z):
    """(K, dims) log multipliers -> K weight sets for _teach (what is not among the dims stays as the parts were made)."""
    import torch
    base, names = parts["weights"], list(parts["names"])
    K, dev = Z.shape[0], Z.device
    th = {"x": torch.ones(K, len(names), device=dev)}
    for j, d in enumerate(dims):
        if d.startswith("x:"):
            th["x"][:, names.index(d[2:])] = torch.exp(Z[:, j])
        else:
            th[d] = float(base[d]) * torch.exp(Z[:, j]) if d != "GO_MARGIN" else max(float(base[d]), 1e-4) * torch.exp(Z[:, j])
    for d in ("W_FB", "W_JUDGE", "W_LEVEL", "W_SEAM", "W_REACT", "GO_MARGIN"):
        th.setdefault(d, torch.full((K,), float(base.get(d, 1.0)), device=dev))
    return th


def tune(parts: dict, rounds: int = 10, pop: int = 128, elite: int = 16, chunk: int = 16, seed: int = 0, pull: float = 0.02,
         sigma: float = 0.6, device=None) -> dict:
    """Cross-entropy search, in log space, for teacher weights that meet the pass marks: W_FB, W_JUDGE (when the judge
    is shrunk), W_LEVEL, W_SEAM, W_REACT, a multiplier for each of TUNE_POINTS, and the move-now margin.
    parts: what conductor_net's `teacher` command dumps (held-out real decisions: every teacher's term, the rule points'
    rows, the marks, the justification, the silence cells). Tuned on half of the held-out missions, reported on the other
    half. Objective: how far the pass marks are missed, plus a small pull toward today's weights.
    Returns the weights as environment strings and both halves' pass-mark rows, today's and the tuned ones'. Nothing is
    applied: the main session decides."""
    import torch
    dev = _dev(device)
    mis = parts["mission"].to(dev)
    ids = torch.unique(mis)
    halfA = torch.isin(mis, ids[0::2])
    names = list(parts["names"])
    marks_ = list(PASS_MARKS)
    tune_pts = set(TUNE_POINTS)
    if parts.get("known"):                                   # every point a pass mark or a pass 25 limit asks about
        marks_ += [(x["row"], "share", x["op"], x["lim"]) for x in parts["known"] if x["row"] not in {m_[0] for m_ in PASS_MARKS}]
        tune_pts |= {x["row"].split(": ", 1)[1] if x["row"].startswith("pass 25, ") else x["row"] for x in parts["known"]}
    tuned_p = [i for i, nm in enumerate(names) if nm in tune_pts]
    dims = ["W_FB", "W_LEVEL", "W_SEAM", "W_REACT"] + (["W_JUDGE"] if parts.get("shrink") else []) + \
        (["GO_MARGIN"] if parts.get("go") else []) + [f"x:{names[i]}" for i in tuned_p]
    wide = {"GO_MARGIN": 3.0}                                # the margin starts at 1e-4: it must be able to grow a long way

    theta = lambda Z: _theta(parts, dims, Z)
    half = lambda sel: _half(parts, sel, dev)

    def score(D, Z):
        out, rows_all = [], []
        for k0 in range(0, len(Z), chunk):
            th = theta(Z[k0:k0 + chunk])
            pick, ygo = _teach(D, th)
            rows = _marks_of(D, pick, ygo)
            out.append(_violation(rows, len(pick), dev, marks_))
            rows_all.append(rows)
        return torch.cat(out), rows_all

    def table(D, z):
        th = theta(z[None])
        pick, ygo = _teach(D, th)
        rows = _marks_of(D, pick, ygo)
        t = {nm: {"value": round(float(v[0]), 4), "moments": n} for nm, (v, n) in rows.items()}
        t[ROW_KEEP] = {"value": round(float((pick[0] == 0).float().mean()), 4), "moments": int(pick.shape[1])}
        t["missed by (sum of points)"] = round(float(_violation(rows, 1, dev, marks_)[0]), 4)
        return t

    DA, DB = half(halfA), half(~halfA)
    g = torch.Generator(device="cpu").manual_seed(seed)
    sg0 = torch.tensor([sigma * wide.get(d, 1.0) for d in dims], device=dev)
    mu, sg = torch.zeros(len(dims), device=dev), sg0.clone()
    best_z, best_v, hist = torch.zeros(len(dims), device=dev), None, []
    with torch.no_grad():
        for r in range(rounds):
            Z = mu[None] + sg[None] * torch.randn(pop, len(dims), generator=g).to(dev)
            Z[0] = best_z                                        # today's weights (round 1) / the best so far stay in the race
            obj = score(DA, Z)[0] + pull * (Z / sg0[None]).pow(2).mean(1)
            order = obj.argsort()
            el = Z[order[:elite]]
            mu, sg = el.mean(0), el.std(0).clamp_min(0.02)
            if best_v is None or float(obj[order[0]]) < best_v:
                best_v, best_z = float(obj[order[0]]), Z[order[0]].clone()
            hist.append(round(float(obj[order[0]]), 4))
        zero = torch.zeros(len(dims), device=dev)
        res = {"dims": dims, "objective by round (tuning half)": hist,
               "pass marks": [f"{n_} {f_} {o_} {l_:g}" for n_, f_, o_, l_ in marks_],
               "today, tuning half": table(DA, zero), "tuned, tuning half": table(DA, best_z),
               "today, other half": table(DB, zero), "tuned, other half": table(DB, best_z),
               "decisions (tuning half, other half)": [int(halfA.sum()), int((~halfA).sum())]}
    th = theta(best_z[None])
    vals = {d: round(float(th[d][0]), 5) for d in ("W_FB", "W_LEVEL", "W_SEAM", "W_REACT", "W_JUDGE", "GO_MARGIN") if d in dims}
    xs = {names[i]: round(float(th["x"][0, i]), 4) for i in tuned_p}
    res["tuned"] = dict(vals, **{"x:" + k: v for k, v in xs.items()})
    env = {TUNE_ENV[d]: f"{v:g}" for d, v in vals.items()}
    old = [x for x in str(parts.get("fb_x") or "").split(";") if "=" in x]
    from . import feedback as FB                             # (a short name must find one point among ALL the code's points:
    every = sorted(set(names) | {p_[0] for p_ in FB.POINTS_1219} | {p_[0] for p_ in FB._NEW_REST})   # the next run may have more in force)
    env["CONDUCTOR_FB_X"] = ";".join(old + [f"{_prefix(k, every)}={v:g}" for k, v in xs.items()])
    res["env"] = env
    res["note"] = ("Not applied. The points' multipliers go on top of any CONDUCTOR_FB_X the parts were made with (kept first in the "
                   "string); CONDUCTOR_FB_X matches a point by the start of its name, set it as ONE variable.")
    return res


def _prefix(name: str, names) -> str:
    """The shortest start of a point's name that names only that point and holds no quote, '=' or ';' (CONDUCTOR_FB_X
    matches by the start of the name; a quote would break a chain script's line)."""
    for k in range(4, len(name) + 1):
        p = name[:k]
        if any(ch in p for ch in "'\"=;"):
            break
        if sum(n.startswith(p.strip()) for n in names) == 1:
            return p.strip()
    return name


# ── command line ─────────────────────────────────────────────────────────────────────────────────────────────────────
def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    opt = lambda n, d=None: a[a.index(n) + 1] if n in a and a.index(n) + 1 < len(a) else d
    if a[:1] == ["flags"]:
        side = None
        if opt("--sidecar"):
            try:
                side = json.load(open(opt("--sidecar"), encoding="utf-8"))
            except (OSError, ValueError) as e:
                print(f"TEACHER FLAGS: switch file {opt('--sidecar')}: {e}", flush=True)
                return EXIT_FLAGS
        bad = flag_problems(None, steps=int(opt("--steps")) if opt("--steps") else None,
                            need=[x if x.startswith("CONDUCTOR_") else "CONDUCTOR_" + x for x in (opt("--need") or "").split(",") if x],
                            sidecar=side)
        for b in bad:
            print("TEACHER FLAGS: " + b, flush=True)
        if not bad:
            s = Switches()
            print("teacher flags ok: " + " ".join(k for k, v in vars(s).items() if v is True), flush=True)
        return EXIT_FLAGS if bad else 0
    if a[:1] == ["passes"] and len(a) >= 2:
        rep = json.load(open(a[1], encoding="utf-8"))
        ex = rep.get("teacher exam", rep)
        ok, bad = teacher_passes(ex)
        for ln in pass_table(ex):
            print("teacher | " + ln, flush=True)
        print("the teachers pass" if ok else f"the teachers FAIL {len(bad)} pass mark(s): no net is trained on them", flush=True)
        return 0 if ok else EXIT_TEACHER
    if a[:1] == ["fit"] and len(a) >= 2:
        rep = json.load(open(a[1], encoding="utf-8"))
        runs = rep.get("net against its teachers, after each round") or []
        stopped = rep.get("stopped: the net does not fit its teachers after round")
        if not runs:
            print("no net-against-teachers exam in this report (CONDUCTOR_TGT_EXAM was off)", flush=True)
            return 0
        last = runs[-1]
        for b in last.get("rows that do not fit") or []:
            print(f"fit | {b['row']} | {b['what']}: net {b['net']} against teachers {b['teachers']} ({b['moments']} moments)", flush=True)
        ok = bool(last.get("fits")) and stopped is None
        print("the net fits its teachers" if ok else "the net does NOT fit its teachers: no further round", flush=True)
        return 0 if ok else EXIT_FIT
    if a[:1] == ["tune"] and len(a) >= 2:
        import torch
        from .gpu import job
        tag = opt("--tag") or os.path.basename(a[1]).replace("teacher_parts_", "").replace(".pt", "")
        out = os.path.join(HERE, "cache", "nn", f"teacher_tune_{tag}.json")
        with job("teacher_target tune", need_mb=3000):
            parts = torch.load(a[1], map_location="cpu", weights_only=False)
            res = tune(parts, rounds=int(opt("--rounds", 10)), pop=int(opt("--pop", 128)))
        res["parts"] = os.path.basename(a[1])
        with open(out + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
        os.replace(out + ".tmp", out)
        print(json.dumps({k: res[k] for k in ("tuned", "env", "today, other half", "tuned, other half")}, indent=1), flush=True)
        print(f"written: {out} (nothing applied)", flush=True)
        return 0
    print(__doc__)
    return 0


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    raise SystemExit(main())
