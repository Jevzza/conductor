"""One night of training, in order, each step only if the one before did its job (2026-12-23).

  1 foresight    learns enemy arrivals from every recording so far; kept only if it does no worse on the held-out missions
  2 join teacher cohere.py; its exam decides whether anything may learn from it
  3 round        plan + preflight + one self-training round of the Conductor net with the new join teacher

  python -m conductor.nn.night run <pass> --parent NET [--until HH:MM] [--steps N] [--teacher-steps N] [--no-foresight] [--sit TRY]
  python -m conductor.nn.night smoke              step 2 for 60 steps on a few songs: plumbing only
Nothing is installed. Exit: 0 done, 6 the join teacher failed its exam (no round), else the failing step's code.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time

from .seam import HERE, OUT

FORE = os.path.join(HERE, "models", "foresee.pt")
NEW = {"CONDUCTOR_COHERE": "1"}
WANT = ("CONDUCTOR_COHERE", "CONDUCTOR_BLEND_CTL")
PROBE = ("import random,sys\nfrom conductor import routes as R\nfrom conductor.nn import cohere as C\n"
         "n=[R.gen_sample(random.Random(s),True) for s in range(40)]+[R.short_sample(random.Random(s),2) for s in range(40)]\n"
         "k=sum(map(R.has_ctl,n))\nprint('blend controls in',k,'of 80 drawn blends; join teacher on:',C.ON,'passed:',C.usable())\n"
         "sys.exit(0 if R.BLEND_CTL and k>20 and C.ON and C.usable() else 1)")
# --join-ear: the teacher of 2026-12-25 (nn/join_ear.py), already fitted and past its marks; nothing of cohere.py's own exam
EAR_NEW, EAR_WANT = {"CONDUCTOR_JOIN_EAR": "1", "CONDUCTOR_COHERE": "0"}, ("CONDUCTOR_JOIN_EAR", "CONDUCTOR_BLEND_CTL", "CONDUCTOR_MORE_BLENDS", "CONDUCTOR_REAL_FIGHT", "CONDUCTOR_NET_EAR", "CONDUCTOR_CLASH", "CONDUCTOR_KNOWN")
EAR_PROBE = PROBE.replace("from conductor.nn import cohere as C\n", "from conductor.nn import join_ear as C, conductor_net as N\nC.ON=N.JOIN_EAR and N.MB.N_MORE > 0\nprint(N.MB.N_MORE, 'more blends a moment')\n").replace(
    "sys.exit(0 if ", "from conductor.nn import fight_check as F\nsys.exit(0 if F.probe() and ")   # 2026-12-25: both new parts do something
SUM = os.path.join(OUT, "night.json")


def step(name, *a, env=None) -> int:
    print(f"\n=== {time.strftime('%H:%M:%S')} {name}", flush=True)
    t0 = time.time()
    rc = subprocess.run([sys.executable, "-u", *(("-c", PROBE) if a[0] == "-c" else ("-m", *a))], cwd=HERE, env=env).returncode
    print(f"=== {name}: exit {rc}, {(time.time() - t0) / 60:.1f} min", flush=True)
    return rc


def last_check() -> dict:
    from .foresee_check import HIST
    return json.loads(open(HIST, encoding="utf-8").read().splitlines()[-1])


def foresight(S) -> bool:
    chk = lambda note: step("prediction score, " + note, "conductor.nn.foresee_check", "--since", "2026-12-15", "--hold", "--note", note)
    old = FORE + ".before"
    import torch
    knows = lambda: sorted(torch.load(FORE, map_location="cpu", weights_only=False).get("oof", {}))
    k0 = knows()
    if chk("before"):
        return False
    a = last_check()
    shutil.copy2(FORE, old)
    if step("read the recordings", "conductor.nn.foresee", "build") or step("learn arrivals", "conductor.nn.foresee", "train") or chk("after"):
        shutil.copy2(old, FORE)
        S["foresight"] = "failed: the old one stays"
        return False
    b = last_check()
    ok = b["rank 10s"] >= a["rank 10s"] - 0.005 and b["rank 5s"] >= a["rank 5s"] - 0.005
    if not ok:
        shutil.copy2(old, FORE)
    q = ("rank 5s", "rank 10s", "foresight", "foresight, as many warnings as the hand rule")
    S["foresight"] = {"kept": ok, "recordings with forecasts for the net's training": [len(k0), len(knows())], "before": {k: a[k] for k in q}, "after": {k: b[k] for k in q}, "hand rule": b["hand rule"]}
    return ok


def run(pass_, parent, until=None, steps=None, tsteps=None, fore=True, sit=None, ear=False) -> int:
    global PROBE
    new, want = (EAR_NEW, EAR_WANT) if ear else (NEW, WANT)
    PROBE = EAR_PROBE if ear else PROBE
    S = {"started": time.strftime("%F %T"), "pass": pass_}

    def out(rc, why):
        S.update(ended=time.strftime("%F %T"), exit=rc, result=why)
        json.dump(S, open(SUM, "w", encoding="utf-8"), indent=1)
        print("\n" + json.dumps(S, indent=1), flush=True)
        return rc
    from . import cohere as CH, join_ear as JE, net_ear as NH
    need = [p for p in (*((JE.MODEL, JE.REPORT, NH.FILE) if ear else (CH.RATED, CH.EXAM)), FORE, parent, os.path.splitext(parent)[0] + ".env.json", FLAGS) if not os.path.exists(p)]
    if need:
        return out(5, f"missing: {need}")
    if fore:
        foresight(S)
    if sit and not ear:                                                                      # the try chosen on the held-back missions
        for f in (CH.REPORT,):                                                               # an old "pass" must never count for this one
            if os.path.exists(f):
                os.replace(f, f + ".before")
    if not ear and (step("the exam: " + sit, "conductor.nn.cohere", "sit", sit) if sit else step("join teacher", "conductor.nn.cohere", "train", *([str(tsteps)] if tsteps else []))):
        return out(1, "the join teacher's training broke")
    r = json.load(open(JE.REPORT if ear else CH.REPORT, encoding="utf-8"))
    S["join teacher"] = {k: v for k, v in r.items() if k != "history"}
    if not (JE if ear else CH).usable():
        return out(6, "the join teacher failed its exam: the net does not learn from it")
    env = {k: v for k, v in os.environ.items() if not k.startswith("CONDUCTOR_")}
    env.update(json.load(open(FLAGS, encoding="utf-8")), **new)
    if step("plan the round", "conductor.nn.rounds", "plan", pass_, "--parent", parent, "--seed-base", str(100 * int("".join(filter(str.isdigit, pass_)))), env=env):
        return out(5, "the round could not be planned")
    fl = json.load(open(os.path.join(OUT, "rounds", pass_, "state.json"), encoding="utf-8"))["flags"]
    off = [k for k in want if fl.get(k) != "1"]                                              # the night's own features, really on
    if off or step("features on", "-c", None, env=env):
        return out(5, f"not on in the round's switches: {off or 'the modules read them as off'}")
    if step("preflight", "conductor.nn.rounds", "preflight", pass_, env=env):
        return out(5, "preflight failed: no round")
    a = ["run", pass_, "--rounds-tonight", "1", "--max-rounds", "1"] + (["--until", until] if until else []) + (["--steps", steps] if steps else [])
    rc = step("the round", "conductor.nn.rounds", *a, env=env)
    st = json.load(open(os.path.join(OUT, "rounds", pass_, "state.json"), encoding="utf-8"))
    S["round"] = [{k: r_.get(k) for k in ("k", "verdict", "net")} for r_ in st["rounds"]]
    return out(rc, "round finished" if rc == 0 else "the round stopped")


FLAGS = os.path.join(OUT, "next_flags.json")

# 2026-12-26: what stops it learning its practice missions by heart? Every setting from the same start on a finished round's data
BAKE = ("as now:cap=1400,steps=4000;settles:steps=1400;small steps:lr=1e-4,steps=1400;average:steps=1400,ema=0.995;"
        "small+average:lr=1e-4,steps=1400,ema=0.995;evener draws:steps=1400,ema=0.995,flat=0.5;"
        "noise:steps=1400,ema=0.995,drop=0.3,noise=0.1;from nothing:lr=6e-4,steps=4000,ema=0.998,fresh=1")

# 2026-12-26 user: "that one can go": songs and missions it never practised on; the old net, the old net shrunk, a fresh one, and a
# fresh one that did get the hidden songs (what that one does better on them is what knowing a song is worth)
HIDE = "fresh:lr=6e-4,steps=1600,fresh=1,hide=1;shrunk:lr=4e-4,steps=1000,shrink=0.6,hide=1;old:steps=800,hide=1;fresh, all songs:lr=6e-4,steps=1600,fresh=1"


def _env(pass_):
    """A finished round's own switches, then what <round folder>/try_env.json says (the teachers' new weights: no render changes)."""
    from . import rounds as RD
    st = json.load(open(os.path.join(OUT, "rounds", pass_, "state.json"), encoding="utf-8"))
    rnd = st["rounds"][-1]
    env, f = RD.clean_env(RD.train_env(st, rnd["k"], rnd)), os.path.join(RD.rdir(pass_, rnd["k"]), "try_env.json")
    if os.path.exists(f):
        env.update(json.load(open(f, encoding="utf-8")))
        print("with", open(f, encoding="utf-8").read(), flush=True)
    return env, rnd


def teachers(pass_) -> int:
    from . import rounds as RD
    return step("the teachers alone", "conductor.nn.conductor_net", "teacher", "all", "5", str(RD.COPIES), "2.0", env=_env(pass_)[0])


# the same start and steps, with and without a fifth of the practice missions: how much better it does on those when it did
# practise them is the memorising, nothing else
HIDE_M = "missions hidden:lr=6e-4,steps=1000,fresh=1,hide=1;all missions:lr=6e-4,steps=1000,fresh=1"


def bakeoff(pass_, what=None, hide=0, hide_m=0) -> int:
    from . import learn, rounds as RD
    env, rnd = _env(pass_)
    env["CONDUCTOR_STEP_BAKEOFF"] = what or (HIDE if hide else HIDE_M if hide_m else BAKE)
    if hide_m:
        env["CONDUCTOR_STEP_HIDE_MISSIONS"] = str(hide_m)
    if hide:
        env["CONDUCTOR_STEP_HIDE"] = str(hide)
    [learn.parse(x.split(":")[1]) for x in env["CONDUCTOR_STEP_BAKEOFF"].split(";")]          # a typo stops here, not in an hour
    return step("side by side", "conductor.nn.conductor_net", "run", "all", "5", str(int(rnd.get("steps") or RD.STEPS)), str(RD.COPIES), "2.0", "-", "1", "live", env=env)


def again(pass_, how, hide="0.12") -> int:
    """A real run on a finished round's stored practice, with the settings `how` (learn.py) and the round's try_env.json: the
    net goes to the round folder (night_best.pt, last.pt, report*.json: move the round's own away first)."""
    from . import learn, rounds as RD
    env, rnd = _env(pass_)
    s = learn.parse(how)
    if not s["hide"] or not float(hide):
        raise SystemExit("again: hide=1 and a share: it picks its weights on missions it did not practise")
    env.update(CONDUCTOR_STEP_LEARN=how, CONDUCTOR_STEP_HIDE_MISSIONS=hide)
    env.pop("CONDUCTOR_STEP_BAKEOFF", None)
    off = [k for k in EAR_WANT if env.get(k) != "1"]
    if off:
        return print("not on:", off) or 5
    ck = os.path.join(RD.rdir(pass_, rnd["k"]), "train_ckpt.pt")
    if os.path.exists(ck):
        os.remove(ck)
    return step("training", "conductor.nn.conductor_net", "run", "all", "5", str(s["steps"]), str(RD.COPIES), "2.0", "-", "1", "live", env=env)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    a = sys.argv[1:]
    opt = lambda n: a[a.index(n) + 1] if n in a else None
    if a[:1] == ["smoke"]:
        sys.exit(step("smoke", "conductor.nn.cohere", "smoke", "60", "60"))
    if a[:1] == ["tries"]:                                                                   # tries NAME[,steps,lr,wreal,made,seed] ...: no exam, no net
        if "--steady" in a:                                                                  # joins only, no volume changes (2026-12-24 user)
            a.remove("--steady")
            os.environ["CONDUCTOR_COHERE_STEADY"] = "1"
        if "--hear" in a:                                                                    # hears like MERT, learns no rating (2026-12-25)
            a.remove("--hear")
            os.environ["CONDUCTOR_COHERE_HEAR"] = "1"
        if "--ear" in a:                                                                     # the user's ear is the exam (2026-12-24)
            a.remove("--ear")
            os.environ["CONDUCTOR_COHERE_EAR"] = "1"
        sys.exit(max([step("try " + t, "conductor.nn.cohere", "try", *t.split(",")) for t in a[1:]] or [1]))
    if a[:1] == ["teachers"]:                                                                # teachers PASS: their exam + the parts for the tuner
        sys.exit(teachers(a[1]))
    if a[:1] == ["hide"]:                                                                    # hide PASS [settings]
        sys.exit(bakeoff(a[1], a[2] if len(a) > 2 else None, 0.2))
    if a[:1] == ["again"]:                                                                   # again PASS SETTINGS [share]
        sys.exit(again(*a[1:4]))
    if a[:1] == ["hide_missions"]:
        sys.exit(bakeoff(a[1], a[2] if len(a) > 2 else None, 0, 0.2))
    if a[:1] == ["bakeoff"]:                                                                 # bakeoff PASS [settings]: no net is made
        sys.exit(bakeoff(*a[1:3]))
    if a[:1] != ["run"] or len(a) < 2 or not opt("--parent"):
        print(__doc__)
        sys.exit(1)
    sys.exit(run(a[1], os.path.abspath(opt("--parent")), opt("--until"), opt("--steps"), opt("--teacher-steps"), "--no-foresight" not in a, opt("--sit"), "--join-ear" in a))
