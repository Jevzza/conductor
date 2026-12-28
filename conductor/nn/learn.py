"""How the net learns, not what (2026-12-26 user: "fix the memorising"). Every run stopped at step 1000-1400 of a schedule
made for 4000, so it ended with the learning rate still near its top, and the weights kept were those of step 200-400.

CONDUCTOR_STEP_LEARN   = "lr=1e-4,steps=1400,ema=0.995": the settings of a real run (off: the run it always was)
CONDUCTOR_STEP_BAKEOFF = "name:lr=..,steps=..;name2:..." : after one set-up, each setting learns from the same start on the
                         same data; numbers to <round folder>/bakeoff.json, no net is kept and the run ends there.
(Names under STEP_: outside the key of the stored moves and renders, so those are used again.)

lr     top learning rate          steps  the schedule: up over the first tenth, down to nothing at the end
cap    stop here (0: at steps)    ema    the running average of the weights is what is checked and kept (0: the weights)
drop   dropout                    wd     weight decay
flat   how often a decision is drawn, to this power (1: as the weights say, 0: all alike)
noise  random error on the inputs, in their own spread
fresh  1: from random weights instead of the parent net
shrink the parent's weights times this, plus random weights times the rest (shrink and perturb)
hide   1: never practises on the hidden songs: CONDUCTOR_STEP_HIDE = the share of the songs hidden, "0.2" (by title, the same every run)
"""
import json
import os

KNOWN = {"lr": None, "steps": None, "cap": 0, "ema": 0.0, "drop": None, "wd": None, "flat": 1.0, "noise": 0.0, "fresh": 0, "shrink": 0.0, "hide": 0}


def parse(s: str) -> dict:
    out = dict(KNOWN)
    for p in filter(None, (x.strip() for x in s.split(","))):
        k, v = p.split("=")
        if k not in KNOWN:
            raise SystemExit(f"learn: no setting called {k!r}; there are {sorted(KNOWN)}")
        out[k] = int(float(v)) if k in ("steps", "cap", "fresh", "hide") else float(v)
    return out


ONE = parse(os.environ["CONDUCTOR_STEP_LEARN"]) if os.environ.get("CONDUCTOR_STEP_LEARN", "").strip() else None
MANY = {n.strip(): parse(v) for n, v in (x.split(":") for x in os.environ.get("CONDUCTOR_STEP_BAKEOFF", "").split(";") if x.strip())}

HIDE = float(os.environ.get("CONDUCTOR_STEP_HIDE", "0") or 0)
# CONDUCTOR_STEP_HIDE_MISSIONS = "0.2": hide=1 then keeps whole practice recordings out instead (their copies and replays too).
# 2026-12-26: the usual "unseen" decisions come from old recordings with another system's music, not from the net's own play as
# the practice ones do, so the gap between the two was never memorising alone
HIDE_M = float(os.environ.get("CONDUCTOR_STEP_HIDE_MISSIONS", "0") or 0)


def hidden_missions(counts: dict) -> set:
    """Whole recordings, in a fixed random order, until HIDE_M of the practice decisions is reached."""
    import hashlib
    out, got, tot = set(), 0, sum(counts.values())
    for r in sorted(counts, key=lambda t: hashlib.md5(("hide2" + t).encode()).hexdigest()):
        if got + counts[r] <= HIDE_M * tot * 1.1:
            out.add(r)
            got += counts[r]
    return out


def hidden_songs(keys, meta, plays) -> set:
    """The songs kept out of practice: about HIDE of those that play (whole titles, picked in a fixed random order until their
    share of the decisions is reached) and of those only ever offered."""
    import hashlib
    name = lambda k: str((meta.get(k) or {}).get("title") or k).lower()
    order = sorted({name(k) for k in keys}, key=lambda t: hashlib.md5(("hide1" + t).encode()).hexdigest())
    n = {}
    for k, c in plays.items():
        n[name(k)] = n.get(name(k), 0) + c
    out, got, tot = set(), 0, sum(n.values())
    for t in (t for t in order if t in n):
        if got + n[t] <= HIDE * tot * 1.1:
            out.add(t)
            got += n[t]
    rest = [t for t in order if t not in n]
    out |= set(rest[:round(HIDE * len(rest))])
    return {k for k in keys if name(k) in out}


class Ema:
    """The running average of a net's weights; young averages follow faster, so the start does not linger."""

    def __init__(self, net, decay: float):
        self.net, self.decay, self.n = net, decay, 0
        self.avg = {k: v.detach().clone() for k, v in net.state_dict().items()}

    def update(self):
        import torch
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        with torch.no_grad():
            for k, v in self.net.state_dict().items():
                self.avg[k].lerp_(v, 1 - d) if v.is_floating_point() else self.avg[k].copy_(v)

    def __enter__(self):
        self.raw = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
        self.net.load_state_dict(self.avg)

    def __exit__(self, *a):
        self.net.load_state_dict(self.raw)
        self.raw = None


def set_drop(net, p):
    import torch
    for m in net.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = p
        elif isinstance(m, torch.nn.MultiheadAttention):
            m.dropout = p


def crossed(curve, key) -> dict:
    """The step chosen on one half of the unseen missions, its number on the other half, both ways: a step picked and graded
    on the same missions flatters every setting, the noisy ones most."""
    import numpy as np
    a = np.array([c["halves"] for c in curve])                      # (checks, 2 halves, numbers)
    j = 0
    got = {}
    for name in key:
        got[name] = round(float(np.mean([a[a[:, h, j].argmin(), 1 - h, key.index(name)] for h in (0, 1)])), 4)
    return got


def bake(cnet, start, fresh, draw, learn, measure, out, lr0, wd0, steps0, drop0, every=200):
    """start / fresh: state dicts; draw(flat) -> a function giving one step's batches; learn(opt, *batches, noise) -> loss,
    grads left on cnet; measure() -> (halves [2][numbers], names, extra)."""
    import time

    import torch
    res = {}
    for name, s in MANY.items():
        t0 = time.time()
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        w = s["shrink"]
        cnet.load_state_dict(fresh if s["fresh"] else start if not w else
                             {k: v * w + fresh[k] * (1 - w) if v.is_floating_point() else v for k, v in start.items()})
        set_drop(cnet, drop0 if s["drop"] is None else s["drop"])
        lr, steps = s["lr"] or lr0, s["steps"] or steps0
        cap = min(steps, s["cap"] or steps)
        opt = torch.optim.AdamW(cnet.parameters(), lr=lr, weight_decay=wd0 if s["wd"] is None else s["wd"])
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
        ema = Ema(cnet, s["ema"]) if s["ema"] else None
        batch, curve = (draw(s["flat"], True) if s["hide"] else draw(s["flat"])), []
        cnet.train()
        for step in range(cap + 1):
            if step % every == 0 or step == cap:
                cnet.eval()
                if ema:
                    with ema:
                        halves, names, extra = measure()
                else:
                    halves, names, extra = measure()
                cnet.train()
                curve.append({"step": step, "halves": halves, **extra})
                mean = [round(sum(h[i] for h in halves) / 2, 4) for i in range(len(names))]
                print(f"bakeoff | {name} | step {step} | " + " | ".join(f"{n} {v}" for n, v in zip(names, mean)) + f" | {extra}", flush=True)
            if step == cap:
                break
            loss = learn(opt, *batch(), s["noise"])
            if not torch.isfinite(loss):
                print(f"bakeoff | {name} | broke at step {step}", flush=True)
                break
            torch.nn.utils.clip_grad_norm_(cnet.parameters(), 1.0)
            opt.step()
            sch.step()
            if ema:
                ema.update()
        res[name] = {"settings": s, "names": names, "curve": curve, "fair": crossed(curve, names), "s": round(time.time() - t0)}
        print(f"bakeoff | {name} | FAIR {res[name]['fair']} | {res[name]['s']} s", flush=True)
        json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    return res
