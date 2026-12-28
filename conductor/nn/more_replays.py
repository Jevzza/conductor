"""Extra replays of the recorded training missions, made only to have more training data (2026-12-22, user approved).

The recorded missions are played again by one net on the live path with other dice, so the same game moments are met with other
songs, at other places in them, and just after other answers. The game events are real; the music and the net's moves over
them are GENERATED and never happened in a match. Every file, index row and folder says so, and training keeps the label
(conductor_net._generated_moments). Nothing is trained here. Held-out missions are never played.

    python -m conductor.nn.more_replays PASS ROUND [--seeds 11,12,13,14] [--workers 3] [--start HH:MM] [--until HH:MM]
                                        [--only RECORDING:K] [--out DIR]
Below-normal priority, few workers, two threads each. Darktide starting ends the workers; it goes on once the game has been
closed for 10 minutes. Finished missions are never played twice, so it can be stopped and started at any time.
"""
from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys
import time

from . import rounds as R
from .gpu import free_mb

LABEL = "GENERATED"
CARD_MB = R.CARD_MB                                           # a worker may hold this much on the card (rollout._cap_card; it needs 0.85 GB)
WORKER_MB, SPARE_MB, SPARE_GB = CARD_MB + 400, 3000, 8        # what a worker takes with its driver part / left free on the card / memory left free


def say(d: str, text: str) -> None:
    line = f"{datetime.datetime.now().isoformat(timespec='seconds')} {text}"
    print(line, flush=True)
    with open(os.path.join(d, "log.txt"), "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _next(hhmm: str) -> datetime.datetime:
    h, m = map(int, hhmm.split(":"))
    now = datetime.datetime.now()
    t = now.replace(hour=h, minute=m, second=0, microsecond=0)
    return t if t > now else t + datetime.timedelta(days=1)


def _fit_workers(n: int) -> int:
    """How many workers fit right now (0 = none: wait)."""
    import psutil
    ram = psutil.virtual_memory().available / 1e9
    return max(0, min(n, ((free_mb() or 0) - SPARE_MB) // WORKER_MB, int((ram - SPARE_GB) // 4)))


def _done(d: str, want: list, sha: str, seed: int) -> list:
    """The missions of `want` that have no finished file of this net and these dice yet."""
    from . import rollout as RO
    good = set()                                              # any index row that fits counts, and only with its file there
    for f in os.listdir(d):
        if f.startswith("index") and f.endswith(".json"):
            for n, x in json.load(open(os.path.join(d, f), encoding="utf-8")).items():
                if x["complete"] and x["model_sha"] == sha and x["seed"] == seed and x.get("generated") and os.path.exists(os.path.join(d, n)):
                    good.add(n)
    return [r for r in want if os.path.basename(RO.path_of(d, r["recording"], r["k"])) not in good]


def _lock(root: str):
    """One driver per folder: an OS lock that frees itself when the process dies. Returns the open file (keep it)."""
    fh = open(os.path.join(root, "driver.lock"), "a+")
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f"more_replays: another one already works in {root}")
    return fh


def _wait_quiet(root: str, workers: int, until) -> int:
    """Waits until the game is closed (10 min) and at least one worker fits; 0 = the time is up."""
    told, closed = False, None
    while datetime.datetime.now() < until:
        if R.game_running():
            closed, why = None, "Darktide is running"
        else:
            closed = closed or time.time()
            n = _fit_workers(workers)
            if n and (not told or time.time() - closed >= 600):
                return n
            why = "not enough free memory" if not n else "Darktide was just closed"
        if not told:
            say(root, f"waiting: {why}")
            told = True
        time.sleep(60)
    return 0


def main(a: list) -> int:
    opt = {"--seeds": "11,12,13,14", "--workers": "3", "--start": None, "--until": "08:00", "--only": None, "--out": None}
    rest = []
    while a:
        if a[0] in opt:
            opt[a[0]], a = a[1], a[2:]
        else:
            rest, a = rest + [a[0]], a[1:]
    pass_, k = rest[0], int(rest[1])
    net = R.net_path({"pass": pass_}, k)
    sha = R.sha1(net)
    want = R._train_missions({"pass": pass_})
    held = set(json.load(open(os.path.join(R.HERE, "cache", "nn", "holdout.json"), encoding="utf-8"))["hold"])
    want = [r for r in want if r["recording"] not in held]     # never a mission a net is tested on
    if opt["--only"]:
        want = [r for r in want if f"{r['recording']}:{r['k']}" == opt["--only"]]
    root = os.path.abspath(opt["--out"] or os.path.join(R.HERE, "cache", "nn", "generated", f"{pass_}_r{k}"))
    os.makedirs(root, exist_ok=True)
    lock = _lock(root)                                        # noqa: F841 (held until this process ends)
    R.write_json(os.path.join(root, "GENERATED.json"), {
        "what": "extra replays, GENERATED for training: real game events, made-up music and moves; not real matches, may be inaccurate",
        "net": os.path.basename(net), "net sha1": sha, "seeds": opt["--seeds"], "missions": len(want),
        "made": datetime.datetime.now().isoformat(timespec="seconds"), "by": "conductor.nn.more_replays"})
    if opt["--start"]:
        t = _next(opt["--start"])
        say(root, f"starts at {t:%Y-%m-%d %H:%M}; nothing runs before that")
        while datetime.datetime.now() < t:
            time.sleep(min(300.0, max(1.0, (t - datetime.datetime.now()).total_seconds())))
    until, bad = _next(opt["--until"]), 0
    env = R.clean_env({})
    env["REPLAYS_CARD_MB"] = str(CARD_MB)
    env["REPLAYS_PARENT_PID"] = str(os.getpid())              # a worker ends when this process is gone
    env.update({n: "2" for n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})
    for seed in map(int, opt["--seeds"].split(",")):
        d = os.path.join(root, f"generated_s{seed}")
        os.makedirs(d, exist_ok=True)
        while True:
            todo = _done(d, want, sha, seed)
            if not todo:
                say(root, f"set {seed}: complete ({len(want)} missions)")
                break
            n = _wait_quiet(root, int(opt["--workers"]), until)
            if not n:
                say(root, f"time is up; set {seed} still lacks {len(todo)} missions")
                return 2
            # a recording is one job: its missions stay in order (finished ones are skipped by the player itself)
            recs, parts = {}, [[] for _ in range(n)]
            names = {r["recording"] for r in todo}
            for r in want:
                if r["recording"] in names:
                    recs.setdefault(r["recording"], []).append([r["recording"], r["k"], r["t0"], r["t1"]])
            for v in sorted(recs.values(), key=lambda v: -sum(x[3] - x[2] for x in v)):
                min(parts, key=lambda p: sum(x[3] - x[2] for x in p)).extend(v)
            say(root, f"set {seed}: {len(todo)} missions to play, {n} workers")
            procs, t0, why = [], time.time(), ""
            try:
                for j, part in enumerate(p for p in parts if p):
                    mf = os.path.join(d, f"_missions_w{j}.json")
                    R.write_json(mf, part)
                    fh = open(os.path.join(d, f"rollout_w{j}.log"), "a", encoding="utf-8")
                    procs.append((subprocess.Popen(
                        [sys.executable, "-u", "-m", "conductor.net_director", "rollout", net, "--out", d, "--missions", mf, "--strict",
                         "--worker", f"w{j}", "--seed", str(seed), "--generated", f"{LABEL} replay, dice {seed}, net {os.path.basename(net)}"],
                        cwd=R.HERE, env=env, stdout=fh, stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0), **R.low()), fh))
                while any(p.poll() is None for p, _ in procs):
                    time.sleep(10)
                    why = "Darktide started" if R.game_running() else "time is up" if datetime.datetime.now() >= until else ""
                    if why:
                        break
            finally:
                for p, fh in procs:
                    if p.poll() is None:
                        R.kill_tree(p.pid)
                    p.wait()
                    fh.close()
            left = len(_done(d, want, sha, seed))
            say(root, f"set {seed}: {(time.time() - t0) / 60:.0f} min, {left} missions left{'; ' + why if why else ''}")
            bad = 0 if why or left < len(todo) else bad + 1
            if bad >= 2:
                say(root, f"set {seed}: stopped, two tries without one finished mission (see {d})")
                return 1
    say(root, "all sets complete")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main(sys.argv[1:]))
