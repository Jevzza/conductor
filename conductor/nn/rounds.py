"""Self-training rounds (training fix 2026-12-19, plan phase D): the loop that makes the Conductor net train itself.

One round k:
  rollout     the parent net plays every training mission on the live path (rollout.py --strict, its own switch file,
              the director's dice = k) -> r<k>/rollouts
  train       conductor_net run with CONDUCTOR_ROUNDS=1: the decisions the parent took become the moments (the state it
              had BEFORE deciding), older rounds' moments join thinned to the budget, the candidates are rendered on the
              GPU with a fresh song seed, the teachers score them (package C's exam first: exit 3 = they fail), the net
              learns from the parent, half of each batch from the newest round -> r<k>/conductor_net_<pass>_r<k>.pt
  fit         teacher_target fit on the round's report: how well the net fits its teachers, written down (not a stop)
  sidecar     preflight write + check: the round net's switch file from the frozen switches
  scoreboard  package A's scoreboard on the held-out missions (live path, no audio)
  decide      scoreboard compare against the best net so far: improved / flat / mixed / worse. Two rounds in a row
              without "improved" stop the pass (stop on plateau); 5 rounds at most.
One change per round: round 1 runs the plan's switches (pass 20's + phases B and C); a later round differs from the one
before only by the one change queued with `change` (or not at all).
Promotion (`report`): the best round's net against the installed net: the scoreboard's rule (clearly better on fit or
on moments answered once, by the paired test, silence within its goal line, clearly worse on nothing), G1-G9 no worse on the live-path renders, and the paired gate as
a guard (it blocks only when it says the old net is better). G10 is the user's ear. Nothing is installed.

    python -m conductor.nn.rounds plan <pass> --parent NET [--seed-base 2200]      (switches = the CONDUCTOR_* of the call)
    python -m conductor.nn.rounds change <pass> --name TEXT K=V ...
    python -m conductor.nn.rounds preflight <pass>
    python -m conductor.nn.rounds retry <pass>         after a fix: a pass that stopped on a failed exam may `run` again
    python -m conductor.nn.rounds run <pass> [--rounds-tonight 2] [--max-rounds 5] [--until HH:MM] [--workers N] [--steps N]
    python -m conductor.nn.rounds status <pass>
    python -m conductor.nn.rounds report <pass>
    python -m conductor.nn.rounds smoke [--parent NET] [--minutes 2]     (one short rollout + its moments; no training)
Exit codes: 0 ok, 75 Darktide is running (stopped, resumable), 3 teacher exam failed, 5 preflight,
1 anything else. Everything is written under cache/nn/rounds/<pass>/ (nothing new in models/).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

from .. import pathmap

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.join(HERE, "cache", "nn", "rounds")
P = "CONDUCTOR_"
EXIT_GAME, EXIT_TEACHER, EXIT_FIT, EXIT_FLAGS = 75, 3, 4, 5
MAX_ROUNDS, FLAT_STOP = 5, 2
STEPS, COPIES = 4000, 4                                       # pass 20's steps and made-up copies (round 1 changes only B + C)
PHASES = ("rollout", "train", "fit", "sidecar", "scoreboard", "decide")
# never frozen into a pass: the driver sets these per round, or they would point training at the live files
OWN = (P + "ROUNDS", P + "ROUND_DIR", P + "ROUND", P + "SONG_SEED", P + "INIT", P + "OUT_MODEL", P + "ROLLOUTS", P + "MODEL",
       P + "RCACHE_ADOPT", P + "ROLLOUT_MIX")
FEATURES = (P + "STATE_IN", P + "TGT_PREFLIGHT", P + "TGT_EXAM", P + "MARKS", P + "FB_REST_SPAN",
            P + "JUDGE_REMAP", P + "JUDGE_RELIABILITY", P + "FB_GUESS_CHECK", P + "FB_ROUGH_CALM_DROP",
            P + "INSERT_OVER_BLEND")   # preflight: must be "1"


# ── small helpers ──────────────────────────────────────────────────────────────────────────────────────────
def pdir(pass_: str) -> str:
    return os.path.join(ROOT, pass_)


def rdir(pass_: str, k: int) -> str:
    return os.path.join(pdir(pass_), f"r{k}")


def sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=str)
    os.replace(path + ".tmp", path)


def load_state(pass_: str) -> dict:
    """The pass, its nets' paths as they are called on this computer (stored as the computer that planned it spells them)."""
    return pathmap.each_path(json.load(open(os.path.join(pdir(pass_), "state.json"), encoding="utf-8")), pathmap.local)


def save_state(st: dict) -> None:
    write_json(os.path.join(pdir(st["pass"]), "state.json"), pathmap.each_path(st, pathmap.orig))


def log(st: dict, k, phase: str, event: str, **kv) -> None:
    line = f"{datetime.datetime.now().isoformat(timespec='seconds')} {st['pass']} r{k} {phase} {event} " + \
           " ".join(f"{a}={b}" for a, b in kv.items())
    print(line, flush=True)
    with open(os.path.join(pdir(st["pass"]), "log.txt"), "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def game_running() -> bool:
    try:
        if os.name != "nt":
            # 2026-12-22: only the game itself, a Wine process whose command line STARTS with a Windows path (app._game_running);
            # "darktide" anywhere also met our own folders, recordings and Steam's wrappers
            return subprocess.run(["pgrep", "-f", "-i", r"^[A-Za-z]:[\].*[\]Darktide[.]exe"], capture_output=True, timeout=30).returncode == 0
        out = subprocess.run(["tasklist"], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return False
    return "darktide" in out.lower()


def clean_env(extra: dict | None = None) -> dict:
    """The shell's environment without any CONDUCTOR_* switch, plus `extra`: a child never inherits a stray switch."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(P)}
    env.update({k: pathmap.env(str(v)) for k, v in (extra or {}).items()})
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def frozen_env() -> dict:
    return {k: v for k, v in os.environ.items() if k.startswith(P)}


def kill_tree(pid: int) -> None:
    try:
        import psutil
        p = psutil.Process(pid)
        for c in p.children(recursive=True):
            c.kill()
        p.kill()
    except Exception:
        pass


class GameStarted(Exception):
    pass


def low() -> dict:
    """Linux: a job's processes give way to everything else (Popen options; what they start inherits it). Windows: nothing here."""
    return {} if os.name == "nt" else {"preexec_fn": lambda: os.nice(max(0, 10 - os.nice(0)))}


def call(cmd: list, env: dict, logfile: str, watch_s: float = 20.0) -> int:
    """Run one phase's process; every watch_s the game is looked for: if it runs, the process tree is killed (GameStarted)."""
    os.makedirs(os.path.dirname(logfile), exist_ok=True)
    with open(logfile, "a", encoding="utf-8") as fh:
        fh.write(f"\n=== {datetime.datetime.now().isoformat(timespec='seconds')} {' '.join(cmd)}\n")
        fh.flush()
        pr = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=fh, stderr=subprocess.STDOUT, **low())
        while True:
            try:
                return pr.wait(timeout=watch_s)
            except subprocess.TimeoutExpired:
                if game_running():
                    kill_tree(pr.pid)
                    pr.wait()
                    raise GameStarted(" ".join(cmd[:4]))


CARD_MB = 1200                                                # the most a player side by side with others may hold on the card (rollout._cap_card)


def replay_workers(jobs: int = 99) -> int:
    """How many missions are played side by side (2026-12-21; was 2). Each is one processor thread, ~1.6 GB of graphics
    memory and up to 4 GB of memory (measured: 3.4 GB in one mission); half the threads and 2.5 GB of the card
    stay free. Never fewer than the two it was, where the card has room for them."""
    from .gpu import free_mb
    try:
        import psutil
        ram = int((psutil.virtual_memory().available / 1e9 - 4) // 4)
    except Exception:
        ram = 2
    mb = free_mb() or 0
    return max(2 if mb >= 9000 and jobs > 1 else 1, min(6, jobs, (os.cpu_count() or 4) // 2, (mb - 2500) // (CARD_MB + 400), ram))


def call_many(cmds: list, env: dict, logs: list, watch_s: float = 10.0) -> list:
    """call(), several at once: their exit codes. The game starting ends them all; one failing leaves the others to finish."""
    env = dict(env, **({k: env.get(k, "2") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")} if len(cmds) > 2 else {}))
    if len(cmds) > 1:
        env.setdefault("REPLAYS_CARD_MB", str(CARD_MB + 600))  # 2026-12-22: six uncapped ones ran a 12 GB card out of memory; 12-23: 1200 stopped one worker, 1800 did not
    procs = []
    try:
        for cmd, lf in zip(cmds, logs):
            fh = open(lf, "a", encoding="utf-8")
            procs.append((subprocess.Popen(cmd, cwd=HERE, env=env, stdout=fh, stderr=subprocess.STDOUT, **low()), fh))
        while any(p.poll() is None for p, _ in procs):
            time.sleep(watch_s)
            if game_running():
                raise GameStarted(" ".join(cmds[0][2:5]))
        return [p.returncode for p, _ in procs]
    finally:                                                   # (also on ctrl-c: no player is left behind)
        for p, fh in procs:
            if p.poll() is None:
                kill_tree(p.pid)
            p.wait()
            fh.close()


# ── decisions (pure: unit-tested) ──────────────────────────────────────────────────────────────────────────
# silence that meets its goal line (docs/goals.md G7b: 2 % / 0.5 %) in both nets is no difference between them: 0.0 % against
# 0.2 % made pass 24's round "worse" (2026-12-21 review), and nothing can ever be better than 0
MET = {"silence": 0.02, "silence_bad": 0.02, "silence_crowd": 0.005}
PARENT_ON = ("fit", "fidget")                                 # a round worse on these ("paired": the 95 % interval of the difference) is no parent


def _met(r: dict) -> bool:
    hi = [(r.get(n) or [None, None])[1] for n in ("a_ci", "b_ci")]
    return r["measure"] in MET and None not in hi and max(hi) <= MET[r["measure"]]


def verdict(rows: list) -> dict:
    """One round's scoreboard against the best so far (scoreboard.pair_rows, a = best so far, b = this round): a measure
    is better / worse when the paired test says so (scoreboard.perm_test: whole renders or missions swapped, p < 0.01, the
    same both ways; until 2026-12-22 the two 95 % intervals had to lie apart; silence: and
    not both within its goal line). "not a parent": the 95 % interval of the difference says it is worse on fit or needless moves, so the next round starts from the best net."""
    rows = [r for r in rows if not _met(r) and r["measure"] != "hits"]   # (hits a minute is shown only: none at all is not better)
    way = lambda r: r["clear"] if "clear" in r else r.get("separate_dir")                 # (a compare file from before has no paired test)
    better = [r["measure"] for r in rows if way(r) == "b better"]
    worse = [r["measure"] for r in rows if way(r) == "a better"]
    v = "improved" if better and not worse else "worse" if worse and not better else "mixed" if better else "flat"
    return {"verdict": v, "better on": better, "worse on": worse,
            "not a parent": [r["measure"] for r in rows if r["measure"] in PARENT_ON and r.get("paired") == "a better"]}


def chain_next(st: dict | None, rounds: int = 2) -> tuple:
    """(round the chain has to run next, or None; the training steps that round was started with, or None; minutes the pass
    has used so far) - a chain that is started again picks up here."""
    rs = (st or {}).get("rounds") or []
    used = sum(float(p.get("secs") or 0) for r in rs for p in (r.get("phases") or {}).values()) / 60.0
    for k in range(1, rounds + 1):
        if len(rs) < k:
            return k, None, used
        if "verdict" not in rs[k - 1]:
            return k, rs[k - 1].get("steps"), used
    return None, None, used


def after_round(st: dict, k: int, v: str, net: dict, no_parent: bool = False) -> dict:
    """Book-keeping after round k's verdict: best net, flat run, the next parent, whether the pass stops."""
    if v == "improved":
        st["best"], st["flat_run"] = k, 0
    else:
        st["flat_run"] = st.get("flat_run", 0) + 1
    best_net = st["parent0"] if not st.get("best") else st["rounds"][st["best"] - 1]["net"]
    st["next_parent"] = best_net if v == "worse" or no_parent and v != "improved" else net
    if st["flat_run"] >= FLAT_STOP:
        st["status"], st["why"] = "finished", f"flat for {FLAT_STOP} rounds (stop on plateau)"
    elif k >= st.get("max_rounds", MAX_ROUNDS):
        st["status"], st["why"] = "finished", f"{k} rounds (the most a pass runs)"
    return st


def round_flags(st: dict, k: int) -> tuple:
    """The switches of round k and its one change: round 1 = the plan's; later = the round before + at most one queued
    change. Raises when the queue holds more than one."""
    if k == 1:
        return dict(st["flags"]), {"name": "phases B and C on pass 20's switches (the plan)", "env": {}}
    prev = dict(st["rounds"][k - 2]["flags"])
    q = st.get("queued") or []
    if len(q) > 1:
        raise SystemExit(f"rounds: {len(q)} changes queued for round {k}; one change per round")
    if not q:
        return prev, {"name": "none (same switches, new rollouts and song seed)", "env": {}}
    ch = q[0]
    bad = [n for n in ch["env"] if not n.startswith(P) or n in OWN]
    if bad:
        raise SystemExit(f"rounds: the change sets switches the driver owns: {bad}")
    new = dict(prev)
    for n, v in ch["env"].items():
        if v == "":
            new.pop(n, None)
        else:
            new[n] = v
    return new, ch


def flag_diff(a: dict, b: dict) -> dict:
    return {n: [a.get(n), b.get(n)] for n in sorted(set(a) | set(b)) if a.get(n) != b.get(n)}


def tick_rank(ok) -> int:
    return 2 if ok is True else 0 if ok is False else 1


def goals_no_worse(live_ticks: dict, cand_ticks: dict) -> list:
    """G1-G9 ticks where the candidate is worse than the live net (tick > ? > cross). G10 is the user's ear: never here."""
    out = []
    for g, v in (cand_ticks.get("goals") or {}).items():
        if g.startswith("G10"):
            continue
        lv = (live_ticks.get("goals") or {}).get(g, {}).get("ok")
        if tick_rank(v.get("ok")) < tick_rank(lv):
            out.append(g)
    return out


def promotion(score_pr: dict, gate: dict, goals_worse: list) -> dict:
    """The plan's promotion rule on top of the scoreboard's own (scoreboard.promotion: clearly better on fit or on once by
    the paired test, silence within its goal line, clearly worse on nothing); the gate only guards; G1-G9 no worse than the live net."""
    why = []
    if not score_pr.get("passes"):
        why.append(f"scoreboard: better on {score_pr.get('better on') or 'nothing'}, clearly worse on "
                   f"{score_pr.get('clearly worse on') or 'nothing'}"
                   + ("" if score_pr.get("silence ok", True) else ", silence over its goal line"))
    if gate.get("blocks"):
        why.append("the gate says the old net is better")
    if goals_worse:
        why.append(f"goals worse than the live net: {goals_worse}")
    return {"offer": not why, "why not": why}


# ── plan ───────────────────────────────────────────────────────────────────────────────────────────────────
def _manifest(out: str) -> None:
    """(child process, frozen switches) The missions training uses, each with its number as net_director.snippet counts
    them, found by START TIME (training drops the hub stretches and numbers on, the snippet does not)."""
    from .. import moments as M
    from . import selftrain as ST
    from .conductor_net import _hold_recordings
    hold = _hold_recordings()
    rows_by, spans = [], {}
    for name, rows in ST.missions(None):
        if not rows:
            continue
        if name not in spans:
            path = os.path.join(HERE, "recordings", name)
            spans[name] = [s for s in M._missions(M._events(path)) if s[1] - s[0] > 120]
        t0, t1 = float(rows[0]["t"]), float(rows[-1]["t"])
        # (both the replay's rows and the snippet's steps start 1 s before the stretch: moments.replay, net_director.snippet)
        k = next((i for i, s in enumerate(spans[name]) if abs(float(s[0]) - 1.0 - t0) <= 0.5), None)
        rows_by.append({"recording": name, "k": k, "t0": t0, "t1": t1, "n_rows": len(rows), "minutes": round((t1 - t0) / 60, 1),
                        "role": "held" if name in hold else "train"})
    bad = [r for r in rows_by if r["role"] == "train" and r["k"] is None]
    write_json(out, {"missions": rows_by, "no snippet mission": bad, "hold": sorted(hold)})


def plan(pass_: str, parent: str, seed_base: int = 2200) -> dict:
    d = pdir(pass_)
    if os.path.exists(os.path.join(d, "state.json")):
        raise SystemExit(f"rounds: {pass_} is planned already ({d})")
    env = frozen_env()
    own = [n for n in env if n in OWN or n.startswith(P + "ROUND")]
    if own:
        raise SystemExit(f"rounds plan: these switches are the driver's own, unset them: {own}")
    parent = os.path.abspath(parent)
    if not os.path.exists(parent) or not os.path.exists(os.path.splitext(parent)[0] + ".env.json"):
        raise SystemExit(f"rounds plan: the parent net or its switch file is missing: {parent}")
    os.makedirs(d, exist_ok=True)
    mf = os.path.join(d, "missions.json")
    rc = subprocess.run([sys.executable, "-m", "conductor.nn.rounds", "_manifest", mf], cwd=HERE, env=clean_env(env))
    if rc.returncode or not os.path.exists(mf):
        raise SystemExit("rounds plan: the mission list could not be made")
    man = json.load(open(mf, encoding="utf-8"))
    if man["no snippet mission"]:
        raise SystemExit(f"rounds plan: {len(man['no snippet mission'])} training missions have no live-path mission "
                         f"with the same start: {man['no snippet mission'][:3]}")
    st = {"pass": pass_, "created": datetime.datetime.now().isoformat(timespec="seconds"), "flags": env,
          "parent0": {"path": parent, "sha1": sha1(parent)}, "seed_base": int(seed_base), "rounds": [], "best": None,
          "flat_run": 0, "queued": [], "status": "planned", "max_rounds": MAX_ROUNDS,
          "train missions": sum(r["role"] == "train" for r in man["missions"])}
    save_state(st)
    log(st, 0, "plan", "DONE", parent=os.path.basename(parent), train_missions=st["train missions"],
        train_min=round(sum(r["minutes"] for r in man["missions"] if r["role"] == "train")),
        flags=len(env))
    return st


def change(pass_: str, name: str, kv: list) -> dict:
    st = load_state(pass_)
    if st.get("queued"):
        raise SystemExit(f"rounds: a change is queued already ({st['queued'][0]['name']}); one change per round")
    env = {}
    for x in kv:
        n, _, v = x.partition("=")
        env[n] = v
    st["queued"] = [{"name": name, "env": env}]
    round_flags(dict(st, rounds=st["rounds"] or [{"flags": st["flags"]}]), max(2, len(st["rounds"]) + 1))   # (checks it)
    save_state(st)
    log(st, len(st["rounds"]) + 1, "change", "DONE", name=repr(name), env=env)
    return st


# ── the phases ─────────────────────────────────────────────────────────────────────────────────────────────
def _train_missions(st: dict) -> list:
    man = json.load(open(os.path.join(pdir(st["pass"]), "missions.json"), encoding="utf-8"))
    return [r for r in man["missions"] if r["role"] == "train"]


def _rollout_ok(st: dict, k: int, rnd: dict) -> bool:
    from . import rollout as RO
    d = os.path.join(rdir(st["pass"], k), "rollouts")
    rows = {}
    for f in os.listdir(d) if os.path.isdir(d) else []:
        if f.startswith("index") and f.endswith(".json"):
            rows.update(json.load(open(os.path.join(d, f), encoding="utf-8")))
    for r in _train_missions(st):
        x = rows.get(os.path.basename(RO.path_of(d, r["recording"], r["k"])))
        if not x or not x["complete"] or x["model_sha"] != rnd["parent"]["sha1"] or x["seed"] != k:
            return False
    return True


def phase_rollout(st: dict, k: int, rnd: dict, workers: int) -> None:
    d = os.path.join(rdir(st["pass"], k), "rollouts")
    os.makedirs(d, exist_ok=True)
    by = {}
    for r in _train_missions(st):
        by.setdefault(r["recording"], []).append([r["recording"], r["k"], r["t0"], r["t1"]])
    recs = sorted(by, key=lambda n: -sum(x[3] - x[2] for x in by[n]))
    parts = [[] for _ in range(max(1, workers))]
    for n in recs:                                             # a recording's missions stay in order in one process
        min(parts, key=lambda p: sum(x[3] - x[2] for x in p)).extend(by[n])
    cmds, logs = [], []
    for j, part in enumerate(p for p in parts if p):
        mf = os.path.join(d, f"_missions_w{j}.json")
        write_json(mf, part)
        cmds.append([sys.executable, "-u", "-m", "conductor.net_director", "rollout", rnd["parent"]["path"], "--out", d,
                     "--missions", mf, "--strict", "--worker", f"w{j}", "--seed", str(k)])
        logs.append(os.path.join(d, f"rollout_w{j}.log"))
    log(st, k, "rollout", "WORKERS", n=len(cmds), minutes=",".join(str(round(sum(x[3] - x[2] for x in p) / 60)) for p in parts if p))
    bad = [c for c in call_many(cmds, clean_env(), logs) if c]
    if bad or not _rollout_ok(st, k, rnd):
        raise RuntimeError(f"rollout: exit codes {bad}; complete: {_rollout_ok(st, k, rnd)} (see {d}/rollout_w*.log)")


def train_env(st: dict, k: int, rnd: dict) -> dict:
    rd = rdir(st["pass"], k)
    return dict(rnd["flags"], CONDUCTOR_ROUNDS="1", CONDUCTOR_ROUND_DIR=rd, CONDUCTOR_ROUND=str(k),
                CONDUCTOR_SONG_SEED=str(rnd["song_seed"]), CONDUCTOR_INIT=rnd["parent"]["path"],
                CONDUCTOR_ROLLOUTS=os.path.join(rd, "rollouts"), CONDUCTOR_OUT_MODEL=os.path.join(rd, "last.pt"))


def net_path(st: dict, k: int) -> str:
    return os.path.join(rdir(st["pass"], k), f"conductor_net_{st['pass']}_r{k}.pt")


def phase_train(st: dict, k: int, rnd: dict) -> None:
    rd = rdir(st["pass"], k)
    cmd = [sys.executable, "-u", "-m", "conductor.nn.conductor_net", "run", "all", "5", str(int(rnd.get("steps") or STEPS)), str(COPIES),
           "2.0", "-", "1", "live"]
    rc = call(cmd, clean_env(train_env(st, k, rnd)), os.path.join(rd, "train.log"))
    if rc == EXIT_TEACHER:
        raise Stop(EXIT_TEACHER, "teacher exam failed")
    if rc:
        raise RuntimeError(f"train: exit {rc} (see {rd}/train.log)")
    nb = os.path.join(rd, "night_best.pt")
    if not os.path.exists(nb):
        raise RuntimeError("train: no night_best.pt in the round folder")
    shutil.copyfile(nb, net_path(st, k))
    rnd["net"] = {"path": net_path(st, k), "sha1": sha1(net_path(st, k))}
    ck = os.path.join(rd, "train_ckpt.pt")                     # the round's net is there: nothing to go on from any more
    if os.path.exists(ck):
        os.remove(ck)


def phase_fit(st: dict, k: int, rnd: dict) -> None:
    rd = rdir(st["pass"], k)
    rc = call([sys.executable, "-m", "conductor.nn.teacher_target", "fit", os.path.join(rd, "report.json")],
              clean_env(rnd["flags"]), os.path.join(rd, "fit.log"))
    rnd["fits its teachers"] = rc == 0
    if rc == EXIT_FIT:
        # 2026-12-21 review: written down, no longer a stop. It ended passes 22, 23 and 24 after round 1, so no second round ever
        # ran - and pass 22's net, which failed it on 9 rows, was the biggest gain so far. The scoreboard decides (phase_decide).
        log(st, k, "fit", "NOTE", why="the net does not fit its teachers on every row (see fit.log); the scoreboard decides")
        return
    if rc:
        raise RuntimeError(f"fit: exit {rc}")


def phase_sidecar(st: dict, k: int, rnd: dict) -> None:
    rd, net = rdir(st["pass"], k), net_path(st, k)
    side = os.path.splitext(net)[0] + ".env.json"
    env = clean_env(rnd["flags"])
    for cmd in (["write", side], ["check", "--sidecar", side, "--model", net]):
        rc = call([sys.executable, "-m", "conductor.nn.preflight"] + cmd, env, os.path.join(rd, "sidecar.log"))
        if rc:
            raise Stop(EXIT_FLAGS, f"switch file: preflight {cmd[0]} exit {rc} (see {rd}/sidecar.log)")
    side_ = json.load(open(side, encoding="utf-8"))
    if any(n.startswith(P + "ROUND") for n in side_):
        raise Stop(EXIT_FLAGS, "switch file holds a ROUND switch")


def board_of(model: str) -> str:
    from . import scoreboard as SB
    return SB.board_for(model)                                # (today's code and held-out set: another code or set is another board)


def _board_current(p: str) -> bool:
    """The board counts G4 by today's rule (an older one is counted again from its renders; nothing is rendered twice)."""
    from . import scoreboard as SB
    try:
        b = json.load(open(p, encoding="utf-8"))
        return (b.get("g4 rule", 1) == SB.G4_RULE and b.get("epoch", 1) == SB.RENDER_EPOCH    # (another epoch: played again)
                and b.get("set") == SB.DEFAULT_SET and b.get("g2 rule", 1) == SB.G2_RULE and not b.get("quick"))
    except (OSError, ValueError):
        return False


def scoreboard(st: dict, model: str, logfile: str) -> None:
    """The model's board by today's code on the default held-out set (scoreboard.DEFAULT_SET). What is there stays: a parent
    is played once for as long as the code that shapes a render is the same, however many rounds compare with it."""
    if _board_current(board_of(model)):
        return
    from . import scoreboard as SB
    ms_, sd_ = SB.parse_set(SB.DEFAULT_SET)
    n = replay_workers(len(ms_) * len(sd_))
    if n > 1:                                                  # the test missions side by side; `run` below then only counts
        cmds = [[sys.executable, "-u", "-m", "conductor.nn.scoreboard", "render", model, "--only", "held", "--part", f"{i}/{n}"]
                for i in range(n)]
        codes = call_many(cmds, clean_env(), [f"{os.path.splitext(logfile)[0]}_p{i}.log" for i in range(n)])
        if EXIT_GAME in codes:
            raise GameStarted("scoreboard")
        if any(codes):                                         # (what is missing is played by `run`, one after the other)
            log(st, len(st["rounds"]), "scoreboard", "NOTE", why=f"exit codes {codes} side by side; the rest one by one")
    rc = call([sys.executable, "-u", "-m", "conductor.nn.scoreboard", "run", model, "--only", "held"], clean_env(), logfile)
    if rc == EXIT_GAME:
        raise GameStarted("scoreboard")
    if rc or not _board_current(board_of(model)):
        raise RuntimeError(f"scoreboard {os.path.basename(model)}: exit {rc} (see {logfile})")


def compare_rows(a: str, b: str, logfile: str) -> dict:
    from . import scoreboard as SB
    ta, tb = SB.tag_of(a), SB.tag_of(b)
    p = SB.compare_path(ta, tb, SB.DEFAULT_SET, SB.code_hash())
    if not os.path.exists(p) or json.load(open(p, encoding="utf-8")).get("rule") != SB.COMPARE_RULE or os.path.getmtime(p) < max(os.path.getmtime(board_of(x)) for x in (a, b)):   # (a board counted again)
        rc = call([sys.executable, "-u", "-m", "conductor.nn.scoreboard", "compare", a, b, "--set", SB.DEFAULT_SET], clean_env(), logfile)
        if rc == EXIT_GAME:
            raise GameStarted("compare")
        if rc or not os.path.exists(p):
            raise RuntimeError(f"scoreboard compare: exit {rc} (see {logfile})")
    return json.load(open(p, encoding="utf-8"))


def phase_scoreboard(st: dict, k: int, rnd: dict) -> None:
    lf = os.path.join(rdir(st["pass"], k), "scoreboard.log")
    ref = st["parent0"]["path"] if not st.get("best") else st["rounds"][st["best"] - 1]["net"]["path"]
    scoreboard(st, ref, lf)                                   # (the first reference: the parent's board, once)
    scoreboard(st, rnd["net"]["path"], lf)


def phase_decide(st: dict, k: int, rnd: dict) -> None:
    ref, lf = st["parent0"] if not st.get("best") else st["rounds"][st["best"] - 1]["net"], os.path.join(rdir(st["pass"], k), "scoreboard.log")
    old = [os.path.basename(x["path"]) for x in (ref, rnd["net"]) if not _board_current(board_of(x["path"]))]
    if old:                                                   # the code that shapes a render changed since: a verdict only on the same code
        log(st, k, "decide", "NOTE", why=f"no board by today's code: {', '.join(old)}; played again")
        for x in (ref, rnd["net"]):
            scoreboard(st, x["path"], lf)
    cmp = compare_rows(ref["path"], rnd["net"]["path"], lf)
    if not (cmp.get("on") or {}).get("same code"):
        raise RuntimeError("scoreboard compare: the two nets were played by different code")
    v = verdict(cmp["pairs"])
    rnd["verdict"] = dict(v, against=os.path.basename(ref["path"]), on={n: cmp["on"][n] for n in ("missions", "seeds", "codes")})
    after_round(st, k, v["verdict"], rnd["net"], bool(v["not a parent"]))
    log(st, k, "decide", "ROUND", verdict=v["verdict"], better=",".join(v["better on"]) or "-",
        worse=",".join(v["worse on"]) or "-", best=f"r{st['best']}" if st.get("best") else "parent", flat_run=st["flat_run"],
        next="stop" if st["status"] == "finished" else f"r{k + 1}")


class Stop(Exception):
    def __init__(self, code: int, why: str):
        super().__init__(why)
        self.code, self.why = code, why


def _proof_ok(st: dict, k: int, rnd: dict, ph: str) -> bool:
    """A phase marked done counts only if what it made is still there and the same."""
    if ph == "rollout":
        return _rollout_ok(st, k, rnd)
    if ph in ("train", "fit"):
        return bool(rnd.get("net")) and os.path.exists(rnd["net"]["path"]) and sha1(rnd["net"]["path"]) == rnd["net"]["sha1"]
    if ph == "sidecar":
        return os.path.exists(os.path.splitext(net_path(st, k))[0] + ".env.json")
    if ph == "scoreboard":
        return bool(rnd.get("net")) and os.path.exists(board_of(rnd["net"]["path"]))
    return ph == "decide" and "verdict" in rnd


def _new_round(st: dict, k: int) -> dict:
    flags, ch = round_flags(st, k)
    parent = st["parent0"] if k == 1 else st["next_parent"]
    if k > 1:
        log(st, k, "plan", "CHANGE", name=repr(ch["name"]), diff=json.dumps(flag_diff(st["rounds"][k - 2]["flags"], flags)))
        st["queued"] = []
    return {"k": k, "parent": parent, "song_seed": st["seed_base"] + k, "director_seed": k, "change": ch, "flags": flags,
            "phases": {}}


def _lock(st: dict):
    lp = os.path.join(pdir(st["pass"]), "lock")
    if os.path.exists(lp):
        try:
            import psutil
            if psutil.pid_exists(int(open(lp).read().strip() or 0)):
                raise SystemExit(f"rounds: another driver runs this pass (pid in {lp})")
        except ValueError:
            pass
    open(lp, "w").write(str(os.getpid()))
    return lp


def run(pass_: str, rounds_tonight: int = 2, max_rounds: int = MAX_ROUNDS, until: str | None = None, workers: int | None = None,
        steps: int | None = None) -> int:
    """steps (2026-12-20, --steps): training steps of the rounds this call starts (default STEPS); kept in the round."""
    st = load_state(pass_)
    if st["status"] in ("finished", "teacher exam failed", "net fit failed"):
        print(f"rounds: {pass_} is {st['status']}" + (f" ({st.get('why')})" if st.get("why") else ""))
        return 0 if st["status"] == "finished" else {"teacher exam failed": EXIT_TEACHER, "net fit failed": EXIT_FIT}[st["status"]]
    st["max_rounds"] = max_rounds
    dl = None
    if until:
        h, m = map(int, until.split(":"))
        now = datetime.datetime.now()
        dl = now.replace(hour=h, minute=m, second=0, microsecond=0)
        if dl <= now:
            dl += datetime.timedelta(days=1)
    if workers is None:
        workers = None                                         # as many as fit when the playing starts (replay_workers)
    lp = _lock(st)
    done_tonight = 0
    try:
        while st["status"] != "finished" and done_tonight < rounds_tonight:
            if not st["rounds"] or "verdict" in st["rounds"][-1]:
                k = len(st["rounds"]) + 1
                if k > max_rounds:
                    st["status"], st["why"] = "finished", f"{max_rounds} rounds"
                    break
                st["rounds"].append(dict(_new_round(st, k), steps=int(steps or STEPS)))
                save_state(st)
            rnd = st["rounds"][-1]
            k = rnd["k"]
            st["status"] = "running"
            for ph in PHASES:
                rec = rnd["phases"].get(ph) or {}
                if rec.get("status") == "done" and _proof_ok(st, k, rnd, ph):
                    log(st, k, ph, "SKIP")
                    continue
                if game_running():
                    raise GameStarted(ph)
                last = rec.get("secs") or next((r["phases"].get(ph, {}).get("secs") for r in reversed(st["rounds"][:-1])
                                                if r["phases"].get(ph, {}).get("secs")), 0)
                if dl and datetime.datetime.now() + datetime.timedelta(seconds=last) > dl:
                    st["status"] = "paused"
                    log(st, k, ph, "STOP", why=f"would run past {until}")
                    save_state(st)
                    return 0
                t0 = time.time()
                rnd["phases"][ph] = {"status": "running", "t0": datetime.datetime.now().isoformat(timespec="seconds")}
                save_state(st)
                log(st, k, ph, "START", parent=os.path.basename(rnd["parent"]["path"]), song_seed=rnd["song_seed"])
                {"rollout": lambda: phase_rollout(st, k, rnd, workers or replay_workers()), "train": lambda: phase_train(st, k, rnd),
                 "fit": lambda: phase_fit(st, k, rnd), "sidecar": lambda: phase_sidecar(st, k, rnd),
                 "scoreboard": lambda: phase_scoreboard(st, k, rnd), "decide": lambda: phase_decide(st, k, rnd)}[ph]()
                rnd["phases"][ph].update(status="done", secs=round(time.time() - t0))
                save_state(st)
                log(st, k, ph, "DONE", secs=round(time.time() - t0))
            done_tonight += 1
            save_state(st)
        save_state(st)
        if st["status"] == "finished":
            log(st, len(st["rounds"]), "pass", "DONE", why=repr(st.get("why")), best=f"r{st['best']}" if st.get("best") else "none")
        return 0
    except GameStarted as e:
        _mark(st, "stopped", "stopped (game)")
        log(st, st["rounds"][-1]["k"] if st["rounds"] else 0, str(e), "STOP", why="Darktide is running")
        return EXIT_GAME
    except Stop as e:
        _mark(st, "failed", e.why)
        log(st, st["rounds"][-1]["k"], "-", "FAIL", why=repr(e.why))
        return e.code
    except Exception as e:
        _mark(st, "failed", "failed")
        log(st, st["rounds"][-1]["k"] if st["rounds"] else 0, "-", "FAIL", why=repr(f"{type(e).__name__}: {e}"[:300]))
        return 1
    finally:
        if os.path.exists(lp):
            os.remove(lp)


def retry(pass_: str) -> int:
    """After a fix: a pass that stopped on a failed teacher exam may run again. What is done stays done (missions played,
    moves rendered, training steps up to the last checkpoint); `run` goes on from there."""
    st = load_state(pass_)
    if st["status"] == "finished":
        print(f"rounds: {pass_} is finished")
        return 0
    was, st["status"] = st["status"], "retry"
    st.pop("why", None)
    save_state(st)
    log(st, len(st["rounds"]), "-", "RETRY", was=repr(was))
    return 0


def _mark(st: dict, phase_status: str, status: str) -> None:
    if st["rounds"]:
        for v in st["rounds"][-1]["phases"].values():
            if v.get("status") == "running":
                v["status"] = phase_status
    st["status"] = status
    save_state(st)


# ── preflight, status, report ──────────────────────────────────────────────────────────────────────────────
def preflight(pass_: str) -> int:
    st = load_state(pass_)
    res = []

    def chk(name, ok, val=""):
        res.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {val}", flush=True)

    chk("Darktide not running", not game_running())
    from .gpu import free_mb
    fm = free_mb() or 0
    chk("graphics memory free >= 8000 MB", fm >= 8000, f"{fm} MB")
    du = shutil.disk_usage(HERE)
    chk("disk free >= 40 GB", du.free >= 40e9, f"{du.free / 1e9:.0f} GB")
    shell = frozen_env()
    chk("the shell's switches equal the plan's", shell == st["flags"], json.dumps(flag_diff(st["flags"], shell)) if shell != st["flags"] else "")
    k = len(st["rounds"]) + (0 if st["rounds"] and "verdict" not in st["rounds"][-1] else 1)
    flags = st["rounds"][-1]["flags"] if st["rounds"] and "verdict" not in st["rounds"][-1] else round_flags(st, k)[0]
    off = [n for n in FEATURES if flags.get(n) != "1"]
    chk("key features on", not off, f"off: {off}" if off else " ".join(n[len(P):] for n in FEATURES))
    if os.environ.get("CONDUCTOR_PASS23_CHECK", "0") == "1" or flags.get(P + "W_MOMENTS") is not None:   # pass 23: moment weighting
        try:
            wm_ = float(flags.get(P + "W_MOMENTS", "1"))
        except ValueError:
            wm_ = 0.0
        chk("major/medium moments weighted up (W_MOMENTS > 1)", wm_ > 1.0, str(flags.get(P + "W_MOMENTS")))
    from . import preflight as PF_
    if any(flags.get(n_) == "1" for n_ in PF_.PASS24):       # 2026-12-20 pass 24: its switches all on, hub kept, oversampling > 1
        b24_ = PF_.pass24(flags, need=True)
        chk("pass 24 switches on (ahead, ahead moves, crowd no-jump, hub; AHEAD_WEIGHT > 1; SKIP_HUB=0; teacher max set)",
            not b24_, "; ".join(b24_))
        rc24_ = subprocess.run([sys.executable, "-c", "from conductor.nn import feedback as FB, ahead as AH; import sys; "
                                "sys.exit(0 if (FB.AHEAD and FB.NOJUMP and FB.HUB and AH.ON and 'in the hub' in FB.C) else 1)"],
                               cwd=HERE, env=clean_env(flags), capture_output=True, text=True)
        chk("pass 24 module switches read as on (feedback, ahead moves, hub inputs)", rc24_.returncode == 0, rc24_.stderr.strip()[-200:])
    if any(flags.get(n_) == "1" for n_ in PF_.PASS25):       # 2026-12-21 pass 25
        b25_ = PF_.pass25(flags, need=True)
        chk("pass 25 switches on (short loops, hub moves, loop teachers; pass 24's too; teacher max set)", not b25_, "; ".join(b25_))
        rc25_ = subprocess.run([sys.executable, "-c", "from conductor.nn import feedback as FB, ahead as AH, loops as LP; import sys; "
                                "sys.exit(0 if (FB.LOOP and LP.ON and LP.HUB_MOVES and AH.N_MOVES == 4 and 'fits on for' in FB.C) else 1)"],
                               cwd=HERE, env=clean_env(flags), capture_output=True, text=True)
        chk("pass 25 module switches read as on (loops, hub moves, teachers, inputs)", rc25_.returncode == 0, rc25_.stderr.strip()[-200:])
    if flags.get(P + "FB_GUESS_CHECK") == "1":                # 2026-12-21: a stale guess_check.json trains without any guess, silently
        gc_ = PF_.guess_problem()
        chk("the marker's guesses are measured on today's marks (guess_check.json)", gc_ is None, gc_ or "")
    probe = ("from conductor.nn import mark_reward as MR, conductor_net as CN, state_in as SI; import sys; "
             "sys.exit(0 if (MR.ON and (MR.ROUGH_ON or __import__('os').environ.get('CONDUCTOR_KNOWN') == '1') and MR.COMEBACK and CN.ROUNDS and SI.ON and not SI.BAD) else 1)")
    rc = subprocess.run([sys.executable, "-c", probe], cwd=HERE, env=clean_env(dict(flags, CONDUCTOR_ROUNDS="1")),
                        capture_output=True, text=True)
    chk("module switches read as on (marks, guesses, come-back, rounds, state inputs)", rc.returncode == 0, rc.stderr.strip()[-200:])
    rc = subprocess.run([sys.executable, "-m", "conductor.nn.preflight", "check"], cwd=HERE, env=clean_env(flags),
                        capture_output=True, text=True)
    chk("switch check (nn/preflight.py)", rc.returncode == 0, (rc.stdout + rc.stderr).strip().splitlines()[-1:] or "")
    rc = subprocess.run([sys.executable, "-m", "conductor.nn.teacher_target", "flags", "--need", "TGT_GO,TGT_PREFLIGHT",
                         "--steps", str(STEPS)], cwd=HERE, env=clean_env(flags), capture_output=True, text=True)
    chk("teacher switches (teacher_target flags)", rc.returncode == 0, (rc.stdout + rc.stderr).strip().splitlines()[-1:] or "")
    p0 = st["parent0"]["path"]
    chk("parent net and its switch file", os.path.exists(p0) and os.path.exists(os.path.splitext(p0)[0] + ".env.json")
        and sha1(p0) == st["parent0"]["sha1"], os.path.basename(p0))
    seed = st["seed_base"] + k
    chk("song seed new for this pass and not 20", seed != 20 and all(r["song_seed"] != seed for r in st["rounds"][:-1]), str(seed))
    from .scoreboard import HELD12 as HELD
    man = json.load(open(os.path.join(pdir(pass_), "missions.json"), encoding="utf-8"))
    leak = [h for h in HELD if any(r["recording"].startswith(h[0]) and r["role"] == "train" for r in man["missions"])]
    chk("the scoreboard's held-out missions never train", not leak, str(leak) if leak else "")
    live = os.path.join(HERE, "models", "conductor_net.pt")
    outs = [os.path.normcase(os.path.abspath(train_env(st, r["k"], r)["CONDUCTOR_OUT_MODEL"])) for r in st["rounds"]] + \
           [os.path.normcase(os.path.abspath(net_path(st, max(1, k))))]
    chk("no round writes the live model", os.path.normcase(os.path.abspath(live)) not in outs
        and all(os.path.dirname(o).startswith(os.path.normcase(os.path.abspath(pdir(pass_)))) for o in outs))
    try:
        import psutil
        others = [p.pid for p in psutil.process_iter(["cmdline"]) if "conductor.nn.conductor_net" in " ".join(p.info["cmdline"] or [])
                  and "run" in (p.info["cmdline"] or [])]
    except Exception:
        others = []
    chk("no other training running", not others, str(others) if others else "")
    print("preflight: " + ("all PASS" if all(res) else f"{res.count(False)} FAIL"), flush=True)
    return 0 if all(res) else EXIT_FLAGS


def status(pass_: str) -> int:
    st = load_state(pass_)
    print(f"{pass_}: {st['status']}" + (f" ({st.get('why')})" if st.get("why") else "")
          + f"; best {('r' + str(st['best'])) if st.get('best') else 'the parent'}; flat run {st.get('flat_run', 0)}")
    for r in st["rounds"]:
        ph = " ".join(f"{p}:{(r['phases'].get(p) or {}).get('status', 'todo')}" for p in PHASES)
        print(f"  r{r['k']} parent {os.path.basename(r['parent']['path'])} seed {r['song_seed']} change {r['change']['name']!r}"
              f" | {ph} | {(r.get('verdict') or {}).get('verdict', '')}")
    return 0


def report(pass_: str) -> int:
    from . import goal_check as GC, scoreboard as SB
    st = load_state(pass_)
    d = pdir(pass_)
    lines = []
    if not st.get("best"):
        lines.append(f"{pass_}: no round beat its parent on the scoreboard; nothing to offer.")
        open(os.path.join(d, "promotion.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
        print("\n".join(lines))
        return 0
    cand = st["rounds"][st["best"] - 1]["net"]["path"]
    live = os.path.join(HERE, "models", "conductor_net.pt")
    lf = os.path.join(d, "report.log")
    scoreboard(st, live, lf)
    scoreboard(st, cand, lf)
    tk_c = SB.ticks(json.load(open(board_of(cand), encoding="utf-8")))
    tk_l = SB.ticks(json.load(open(board_of(live), encoding="utf-8")))
    lines.append("Goals tick list (live-path renders of the held-out missions; G10 = the user's ear, never assumed)")
    lines.append(GC.show(tk_c))
    lines.append("")
    lines.append("The installed net, same renders:")
    lines.append(GC.show(tk_l))
    cmp = compare_rows(live, cand, lf)
    pr = (cmp.get("promotion") or [{}])
    pr = pr[0] if isinstance(pr, list) else pr
    rc = call([sys.executable, "-m", "conductor.nn.gate_compare", "guard", live, cand], clean_env(), lf)
    gate = {"blocks": rc == 2}
    worse = goals_no_worse(tk_l, tk_c)
    prom = promotion(pr, gate, worse)
    lines += ["", f"scoreboard: better on {pr.get('better on')}, clearly worse on {pr.get('clearly worse on')}",
              f"gate (a guard only): {'BLOCKS: the old net is better' if gate['blocks'] else 'does not block'}",
              f"G1-G9 worse than the installed net: {worse or 'none'}", ""]
    lines.append("rounds:")
    for r in st["rounds"]:
        lines.append(f"  r{r['k']}: change {r['change']['name']!r}; {(r.get('verdict') or {}).get('verdict', 'not decided')}")
    side = os.path.splitext(cand)[0] + ".env.json"
    if prom["offer"]:
        lines += ["", f"OFFER FOR INSTALL: {os.path.basename(cand)} (then the user's ear decides)",
                  f"  cp \"{cand}\" models/conductor_net_{pass_}_best.pt; cp \"{side}\" models/conductor_net_{pass_}_best.env.json",
                  f"  then install_net.sh with models/conductor_net_{pass_}_best.pt (nothing was installed)"]
    else:
        lines += ["", "NOT offered: " + "; ".join(prom["why not"])]
    txt = "\n".join(lines)
    open(os.path.join(d, "promotion.txt"), "w", encoding="utf-8").write(txt + "\n")
    write_json(os.path.join(d, "promotion.json"), {"candidate": cand, "live": live, "promotion": prom, "scoreboard": pr,
                                                   "gate": gate, "goals worse": worse})
    print(txt)
    return 0


# ── smoke: one short rollout and the moments training would build from it (no training) ───────────────────
def _smoke_moments(d: str, rec: str, t0: float, out: str) -> None:
    """(child process, ROUNDS on) The round's moments of one rolled-out mission, with every cache inside d."""
    from . import conductor_net as CN, selftrain as ST
    CN.DENSE = os.path.join(d, "dense_smoke.pkl")              # never the shared dense cache
    miss = [(n, r) for n, r in ST.missions(None) if n == rec and r and abs(float(r[0]["t"]) - t0) <= 1.0]
    real = CN._round_moments(miss, 2.0)
    write_json(out, {"info": CN.ROUND_INFO, "moments": len(real),
                     "with state": sum("dec_t" in m for m in real), "first": {k: v for k, v in (real[0] if real else {}).items()
                                                                            if k in ("src", "song_s", "since_move", "since_accent",
                                                                                     "blend_left", "busy", "levels", "dec_t")}})


def smoke(parent: str, minutes: float = 2.0) -> int:
    if game_running():
        print("not run: game running")
        return EXIT_GAME
    from .gpu import free_mb
    if (free_mb() or 0) < 6000:
        print(f"not run: {free_mb()} MB of graphics memory free (6000 needed)")
        return 1
    d = os.path.join(ROOT, "smoke_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    rd = os.path.join(d, "r1")
    os.makedirs(os.path.join(rd, "rollouts"), exist_ok=True)
    mf = os.path.join(d, "missions.json")
    rc = subprocess.run([sys.executable, "-m", "conductor.nn.rounds", "_manifest", mf], cwd=HERE, env=clean_env(frozen_env()))
    man = json.load(open(mf, encoding="utf-8"))
    r = min((x for x in man["missions"] if x["role"] == "train" and x["k"] is not None), key=lambda x: x["minutes"])
    msf = os.path.join(d, "one.json")
    write_json(msf, [[r["recording"], r["k"], r["t0"], r["t1"]]])
    t = time.time()
    rc = call([sys.executable, "-u", "-m", "conductor.net_director", "rollout", os.path.abspath(parent), "--out",
               os.path.join(rd, "rollouts"), "--missions", msf, "--strict", "--worker", "w0", "--seed", "1",
               "--minutes", str(minutes)], clean_env(), os.path.join(d, "rollout.log"))
    print(f"smoke rollout: exit {rc}, {time.time() - t:.0f} s ({r['recording']} mission {r['k']}, {minutes} min)", flush=True)
    if rc:
        return 1
    out = os.path.join(d, "moments.json")
    env = clean_env(dict(frozen_env(), CONDUCTOR_ROUNDS="1", CONDUCTOR_ROUND_DIR=rd, CONDUCTOR_ROUND="1",
                         CONDUCTOR_ROLLOUTS=os.path.join(rd, "rollouts")))
    rc = call([sys.executable, "-m", "conductor.nn.rounds", "_smoke_moments", d, r["recording"], str(r["t0"]), out], env,
              os.path.join(d, "moments.log"))
    print(f"smoke moments: exit {rc}")
    if os.path.exists(out):
        print(open(out, encoding="utf-8").read())
    print(f"smoke folder: {d}")
    return 0 if rc == 0 else 1


def main(a: list) -> int:
    opt = lambda n, dflt=None: a[a.index(n) + 1] if n in a and a.index(n) + 1 < len(a) else dflt
    if not a:
        print(__doc__)
        return 1
    cmd = a[0]
    if cmd == "_manifest":
        _manifest(a[1])
        return 0
    if cmd == "_smoke_moments":
        _smoke_moments(a[1], a[2], float(a[3]), a[4])
        return 0
    if cmd == "plan":
        plan(a[1], opt("--parent"), int(opt("--seed-base", 2200)))
        return 0
    if cmd == "change":
        change(a[1], opt("--name", "unnamed"), [x for x in a[2:] if "=" in x and x.startswith(P)])
        return 0
    if cmd == "preflight":
        return preflight(a[1])
    if cmd == "run":
        return run(a[1], int(opt("--rounds-tonight", 2)), int(opt("--max-rounds", MAX_ROUNDS)), opt("--until"),
                   int(opt("--workers")) if opt("--workers") else None, int(opt("--steps")) if opt("--steps") else None)
    if cmd == "retry":
        return retry(a[1])
    if cmd == "status":
        return status(a[1])
    if cmd == "report":
        return report(a[1])
    if cmd == "smoke":
        return smoke(opt("--parent", os.path.join(HERE, "models", "conductor_net_pass20_best.pt")), float(opt("--minutes", 2.0)))
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main(sys.argv[1:]))
