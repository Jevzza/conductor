"""The net practises on its own (2026-12-28 user: "a self-learning loop that is reasonable").

  play    the current net plays recorded missions on the real live path (net_director.snippet), now and then trying another
          choice than its first (its own probabilities, a little of them: TAU). What it saw and chose is kept as it decided
  score   what was then heard, by the one sheet (nn/score_sheet.py)
  learn   choices followed by more points than expected become likelier, the others less likely (PPO: small steps, never far from
          the net it started as). Only its last layers learn (which move, move now or not): what it hears and knows stays
  check   every few rounds it plays missions it never practises on, without trying things. The best of these is kept

No lesson reads the future: the points only come after the choice, and the choice only sees the live inputs.

  python -m conductor.nn.practice exam NET_A NET_B OUT [--workers N]      B against A on the 12 held-out missions, by the same sheet
  python -m conductor.nn.practice run NET OUT --missions FILE [--hours H] [--workers N] [--minutes M]
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import queue
import random
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HEADS = ("out.", "move.", "move2.")
TAU0, TAU1, TAU_MOVE = 0.4, 0.2, 0.5                                  # how freely it tries: move now or not / which one
HORIZON, LAM = 20.0, 0.9                                     # s: what a choice still answers for
CLIP, LR, EPOCHS, KL_STOP, ANCHOR = 0.2, 1e-3, 6, 0.015, 0.05


# ── one player ───────────────────────────────────────────────────────────
def worker(model: str) -> None:
    """Plays what it is handed on stdin, a JSON line each: {rec, k, t0, t1, seed, heads, greedy, out}"""
    real = sys.stdout
    sys.stdout = sys.stderr
    from . import rollout
    rollout._cap_card()
    rollout.apply_env(model)
    import tempfile

    import torch
    from .. import moments as M, net_director as ND
    from . import clash as CL, ear_gate as EG, feedback as FB, gpu, heard as HD, mission_end as ME, scoreboard as SB, score_sheet as SS
    from . import conductor_net as CN, gpu_render as G, join_ear as JE, state_in as SI
    now_, D = {}, ND.NetDirector
    load0, score0, free0 = D._load_on, D._score, D._free
    ear = JE.load()
    from . import gpu_routes as GR
    import shutil

    def fits(off, want):
        """Has the song still something to come that is right for the game as it is now? (not known: yes, leaving it early costs)"""
        key, pos = off if off is not None else (None, 0.0)
        want = 0 if want == 1 else want                         # calm or medium still to come is right unless there is a fight
        sec = [x for x in (GR.struct().get(key) or {"sec": []})["sec"] if x[2] in FB.ROLES]
        return not sec or any(x[1] > pos + 4.0 and SS.LEVEL[want, int(SS.level_of(np.array(FB.ROLES.index(x[2])), None))] >= 0 for x in sec)

    def bar_at(key, pos):
        """s of the bar playing (a slow song's next bar line is further off)"""
        db = np.asarray((GR.struct().get(key) or {"db": []})["db"], np.float64)
        i = int(np.searchsorted(db, pos))
        return float(db[i] - db[i - 1]) if 0 < i < len(db) and 0.8 <= db[i] - db[i - 1] <= 6.0 else 2.0

    def _load_on(self, dev):
        got = load0(self, dev)
        net = got[0]
        if now_["heads"]:
            net.load_state_dict({**net.state_dict(), **torch.load(now_["heads"], map_location=dev)})
        net.out.register_forward_pre_hook(lambda m_, a: now_.__setitem__("feat", a[0].detach()))
        return got

    def _score(self, m, cands, now):
        r = score0(self, m, cands, now)
        now_["ml"] = float(r[1][0])
        return r

    def _free(self, m, cands, sc, now, position, stems_only, *a):
        """Its own probabilities instead of always the top one; the same moves on offer as ever (_free's own masks)"""
        allowed = np.array([not c[0].endswith("stays)") for c in cands])
        if stems_only:
            ins = SI.insert_over_blend(m, CN.DEC)
            allowed &= np.array([i == 0 or c[6] in ("layer", CN.CUT_LABEL) or SI.is_back(c) or (ins and c[6] == "insert") for i, c in enumerate(cands)])
        mask, _ = self._ask(m, cands)
        if mask is not None or "go" not in m:
            return free0(self, m, cands, sc, now, position, stems_only, *a)
        allowed[0] = False
        g0, s0 = float(m["go"]), np.asarray(sc, np.float64)
        if now_["greedy"]:
            go, s1 = g0, s0
        else:
            rng = now_["rng"]
            go = g0 / now_["tau"] + float(rng.logistic())
            s1 = s0 / TAU_MOVE + rng.gumbel(size=len(s0))
            m["go"], sc = go, s1.astype(np.float64)
        keep = np.flatnonzero(allowed)
        moved = bool(go > 0 and len(keep))
        k = int(keep[np.argmax(s1[keep])]) if moved else -1
        cue = free0(self, m, cands, sc, now, position, stems_only, *a)
        q = None
        if cue is not None and k > 0 and cue.action != "layer":           # how the join sounds: the teacher that passed its marks
            with torch.no_grad():
                at, dur = JE.span(cands[k][1], cands[k][4])
                q = float(ear.score(G.render_batch([cands[k][1]], 30.5), [at], [dur])[0])
        rows = np.r_[0, keep]
        now_["dec"].append({"t": float(now), "feat": now_["feat"][torch.as_tensor(rows, device=now_["feat"].device)].half().cpu().numpy(),
                            "moved": moved, "pick": int(np.searchsorted(keep, k)) if moved else -1, "n": len(keep), "go": g0, "q": q,
                            "kind": cands[k][6] if moved else None, "did": bool(cue is not None)})
        return cue
    D._load_on, D._score, D._free = _load_on, _score, _free
    print("READY", file=real, flush=True)
    for line in sys.stdin:
        job = json.loads(line)
        t_w = time.time()
        try:
            tmp = tempfile.mkdtemp(prefix="practice_")          # nothing remembered from an earlier play
            now_.update(heads=job["heads"], greedy=job["greedy"], tau=job["tau"], dec=[], rng=np.random.default_rng(job["seed"]))
            hear, song, left, keys = [], [], [], []
            stem = job["rec"].replace(".jsonl", "")
            path = os.path.join(HERE, "recordings", stem + ".jsonl")

            class Rec(SB.Recorder):
                def __call__(self, now, d, pl, cue):
                    super().__call__(now, d, pl, cue)
                    pn = getattr(d, "_plan", None)
                    tc = None if pn is None else CN.DEC + now - pn[0]
                    if now >= self.rec_from:
                        tr, po = pl.now_playing(), pl.position()
                        song.append((-1, 0.0, 0.0) if tr is None or po is None else (hash(tr.path) % 10 ** 9, float(po), float(now - d._song[1] - tr.duration) if d._song[0] is not None and d._song[1] > 0 else -1e9))
                        if cue is not None:
                            left.append((round(now - self.rec_from, 1), (self._key(self._cur), song[-2][1] if len(song) > 1 else 0.0)))
                        keys.append(self._key(self._cur))
                        hear.append((now, -2 if tc is None or not CN.DEC <= tc < pn[2] else int(HD.heard(pn[1], [tc])[0])))
            keep_, SB.Recorder = SB.Recorder, Rec
            try:
                r, rec, _, mins = SB._one(ND, stem + ".jsonl", job["k"], job["t0"], job["t1"], job["seed"], job.get("cap"), tmp)
            finally:
                SB.Recorder = keep_
            rep = rec.report()
            rep["recording"] = stem
            T = np.asarray(rep["timeline"], np.float64)
            h = dict((round(a - job["t0"], 2), b) for a, b in hear)
            rep["timeline cols"].append("heard")
            rep["timeline"] = np.c_[T, [h.get(round(x, 2), -2) for x in T[:, 0]]]
            t, _, s = SS.of_render(rep, job["t0"])
            won = [e["t_v"] - job["t0"] for e in ME.ends(M._events(path)) if e.get("t_v") and job["t0"] <= e["t_v"] <= job["t1"]]
            s["until"] = min(won) if won else None                                       # the ending has goals of its own
            sg = np.array((song + [song[-1]] * len(t))[:len(t)])
            s["song overstayed"] = (sg[:, 0] >= 0) & (sg[:, 2] > 30.0)
            L64, stuck = 640, np.zeros(len(t), bool)
            for i in range(L64, len(t), 5):
                w = sg[i - L64:i + 1]
                stuck[i:i + 5] = w[0, 0] >= 0 and (w[:, 0] == w[-1, 0]).all() and np.ptp(w[:, 1]) <= 32.0
            s["round and round"] = stuck
            want, off = SS.wanted(t, s["foe"], s["boss"], s["met"]), dict(left)
            for m in s["moves"]:                                                         # nothing in that song fits, or it was stuck: it may be left
                if m["kind"] == "song":
                    i = min(len(t) - 1, int(np.searchsorted(t, m["t"])))
                    m["may leave"] = bool(stuck[i] or not fits(off.get(round(m["t"], 1)), int(want[i])))
                elif m["kind"] == "hit" and keys:
                    i = min(len(keys) - 1, int(np.searchsorted(t, m["t"])))
                    m["bar"] = bar_at(keys[i], sg[i, 1])
            qs = {round(x["t"] - job["t0"], 1): x["q"] for x in now_["dec"] if x["q"] is not None}
            for m in s["moves"]:
                if m["kind"] in ("song", "jump"):
                    m["q"] = qs.get(round(m["t"], 1))
            pts, parts = SS.points(s)
            n_ = lambda *ks: sum(m["kind"] in ks and (s["until"] is None or m["at"] < s["until"]) for m in s["moves"])
            out = {"count": {"changes": n_("song", "jump", "out"), "drop-outs": n_("dip"), "hits": n_("hit")}, "job": job, "t": t + job["t0"], "pts": pts.astype(np.float32), "parts": parts, "min": float(mins), "errors": int(r["errors"]),
                   "dec": now_["dec"], "secs": time.time() - t_w, "cues": len(rep["cues"]), "sheet": s if job["greedy"] else None}
            with open(job["out"] + ".tmp", "wb") as fh:
                pickle.dump(out, fh)
            os.replace(job["out"] + ".tmp", job["out"])
            print("DONE " + job["out"], file=real, flush=True)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print("FAIL " + repr(e)[:300].replace("\n", " "), file=real, flush=True)
        shutil.rmtree(tmp, ignore_errors=True)
        gpu.release()


class Players:
    """The players side by side. One that hangs or ends is started again; its mission is left out of that round."""
    LIMIT_S = 900.0

    def __init__(self, model: str, n: int, logs: str):
        self.model, self.logs = model, logs
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("CONDUCTOR_")}
        self.ps = [self._start(i) for i in range(n)]
        for i in range(n):
            if self._say(i, 300.0) != "READY":
                raise RuntimeError("practice: a player did not start (see worker logs)")

    def _start(self, i):
        p = subprocess.Popen([sys.executable, "-u", "-m", "conductor.nn.practice", "worker", self.model], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=open(os.path.join(self.logs, f"worker{i}.log"), "a"), env=self.env, text=True, cwd=HERE)
        p.said = queue.Queue()

        def read():
            for x in p.stdout:
                p.said.put(x.strip())
            p.said.put("")
        threading.Thread(target=read, daemon=True).start()
        return p

    def _say(self, i, limit) -> str:
        try:
            return self.ps[i].said.get(timeout=limit)
        except queue.Empty:
            return ""

    def play(self, jobs: list, least: float = 0.5) -> list:
        q, res = queue.Queue(), []
        for j in sorted(jobs, key=lambda j: j["t0"] - j["t1"]):
            q.put(j)

        def run(i):
            while True:
                try:
                    j = q.get_nowait()
                except queue.Empty:
                    return
                s = ""
                try:
                    self.ps[i].stdin.write(json.dumps(j) + "\n")
                    self.ps[i].stdin.flush()
                    s = self._say(i, self.LIMIT_S)
                except (OSError, ValueError):
                    pass
                if s == "DONE " + j["out"]:
                    r = pickle.load(open(j["out"], "rb"))
                    if r["errors"]:
                        print("practice: left out, the net stumbled:", j["rec"], j["k"], r["errors"], flush=True)
                    else:
                        res.append(r)
                    continue
                print("practice: a mission failed:", j["rec"], j["k"], s or "the player hung or ended", flush=True)
                if not s.startswith("FAIL"):                            # hung, ended or out of step: a fresh player
                    self.ps[i].kill()
                    self.ps[i] = self._start(i)
                    if self._say(i, 300.0) != "READY":
                        return
        th = [threading.Thread(target=run, args=(i,)) for i in range(len(self.ps))]
        [x.start() for x in th]
        [x.join() for x in th]
        if len(res) < least * len(jobs):
            raise RuntimeError(f"practice: only {len(res)} of {len(jobs)} missions were played")
        return res

    def close(self):
        for p in self.ps:
            try:
                p.stdin.close()
                p.wait(60)
            except (subprocess.TimeoutExpired, OSError):
                p.kill()


# ── learning ─────────────────────────────────────────────────────────────
def gather(plays: list, V=None) -> dict:
    """decisions of a round -> arrays. adv: points a choice brought over the expected (GAE in real time), ret: what V learns"""
    feats, ptr, moved, pick, adv, ret = [], [0], [], [], [], []
    for p in plays:
        dec = p["dec"]
        if len(dec) < 3:
            continue
        td = np.array([d["t"] for d in dec])
        cs = np.r_[0.0, np.cumsum(p["pts"], dtype=np.float64)]
        i = np.searchsorted(p["t"], td - 0.06)                          # (its own cost, rounded to 0.1 s, is its own)
        r = cs[np.r_[i[1:], len(p["pts"])]] - cs[i]
        g = np.exp(-np.diff(np.r_[td, p["t"][-1]]) / HORIZON)
        v = np.zeros(len(dec)) if V is None else V(np.stack([d["feat"][0] for d in dec]))
        a, A_ = 0.0, np.zeros(len(dec))
        for j in range(len(dec) - 1, -1, -1):
            nx = v[j + 1] if j + 1 < len(dec) else 0.0
            a = r[j] + g[j] * nx - v[j] + g[j] * LAM * a
            A_[j] = a
        for d in dec:
            feats.append(d["feat"])
            ptr.append(ptr[-1] + len(d["feat"]))
            moved.append(d["moved"])
            pick.append(d["pick"])
        adv.append(A_)
        ret.append(A_ + v)
    return {"feat": np.concatenate(feats), "ptr": np.array(ptr), "moved": np.array(moved), "pick": np.array(pick),
            "adv": np.concatenate(adv), "ret": np.concatenate(ret)}


class Learner:
    def __init__(self, model: str):
        import torch
        import torch.nn as nn
        ck = torch.load(model, map_location="cpu", weights_only=False)
        self.model = model
        self.ck, d = ck, ck["state"]["att.weight"].shape[1]
        self.d = d
        mk = lambda a: nn.Sequential(nn.Linear(a, d), nn.GELU(), nn.Linear(d, 1))
        self.net = nn.ModuleDict({"out": mk(2 * d), "move": mk(d), "move2": mk(2 * d)}).cuda()
        self.net.load_state_dict({k: v for k, v in ck["state"].items() if k.startswith(HEADS)})
        import copy
        self.base = copy.deepcopy(self.net).eval()
        self.val = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, 128), nn.GELU(), nn.Linear(128, 1)).cuda()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=LR)
        self.vopt = torch.optim.Adam(self.val.parameters(), lr=1e-3, weight_decay=1e-4)
        self.scale, self.tau = None, TAU0

    def heads(self) -> dict:
        return {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}

    def V(self, x):
        import torch
        if self.scale is None:
            return np.zeros(len(x))
        with torch.no_grad():
            return (self.val(torch.as_tensor(x, device="cuda").float())[:, 0] * self.scale[1] + self.scale[0]).cpu().numpy().astype(np.float64)

    def probs(self, net, X, own, n):
        """log p(move now), log p(stay), log p(each row | moving); rows of a decision: 0 = as it is, then what was on offer"""
        import torch
        F = torch.nn.functional
        first = torch.zeros(len(X), dtype=torch.bool, device=X.device)
        first[own[1]] = True
        z = X[first]
        go = (net["move"](z[:, :self.d]) + net["move2"](z))[:, 0] / self.tau
        s = (net["out"](X)[:, 0] / TAU_MOVE).masked_fill(first, -1e9)
        top = torch.full((n,), -1e9, device=X.device).scatter_reduce(0, own[0], s, "amax")
        e = torch.exp(s - top[own[0]])
        z_ = torch.zeros(n, device=X.device).index_add(0, own[0], e * ~first)
        return F.logsigmoid(go), F.logsigmoid(-go), s - top[own[0]] - torch.log(z_.clamp_min(1e-12))[own[0]], first

    def batch(self, D, ids):
        import torch
        n = D["len"][ids]
        off = torch.cumsum(n, 0) - n
        own = torch.repeat_interleave(torch.arange(len(ids), device="cuda"), n)
        rows = torch.arange(len(own), device="cuda") - off[own] + D["ptr"][ids][own]
        return D["feat"][rows].float(), (own, off)

    def learn(self, plays: list) -> dict:
        import torch
        g = gather(plays, self.V)
        D = {"feat": torch.as_tensor(g["feat"], device="cuda"), "ptr": torch.as_tensor(g["ptr"][:-1], device="cuda"),
             "len": torch.as_tensor(np.diff(g["ptr"]), device="cuda")}
        moved, pick = torch.as_tensor(g["moved"], device="cuda"), torch.as_tensor(g["pick"], device="cuda")
        ret = torch.as_tensor(g["ret"], device="cuda", dtype=torch.float32)
        first_time = self.scale is None
        if first_time:
            self.scale = (float(ret.mean()), float(ret.std()) + 1e-6)
        x0, y = D["feat"][D["ptr"]].float(), (ret - self.scale[0]) / self.scale[1]
        N = len(y)
        for _ in range(400 if first_time else 60):
            i = torch.randint(N, (min(N, 4096),), device="cuda")
            loss = ((self.val(x0[i])[:, 0] - y[i]) ** 2).mean()
            self.vopt.zero_grad()
            loss.backward()
            self.vopt.step()
        with torch.no_grad():
            left = float(((self.val(x0)[:, 0] - y) ** 2).mean() / y.var())
        if first_time:                                                          # now it knows what to expect: count again
            g = gather(plays, self.V)
        adv = torch.as_tensor(g["adv"], device="cuda", dtype=torch.float32)
        adv = ((adv - adv.mean()) / (adv.std() + 1e-6)).clamp(-4, 4)
        free = D["len"] > 1                                                     # nothing was on offer: its choice changed nothing

        def logp(net, ids):
            X, own = self.batch(D, ids)
            a, b, c, first = self.probs(net, X, own, len(ids))
            at = own[1] + 1 + pick[ids].clamp_min(0)
            return torch.where(moved[ids], a + c[at.clamp_max(len(c) - 1)], b), a, b, c, own, first
        ids = torch.nonzero(free)[:, 0]
        with torch.no_grad():
            old = torch.zeros(N, device="cuda")
            for k in ids.split(2048):
                old[k] = logp(self.net, k)[0]
        self.net.train()
        kl, ep = 0.0, 0
        for ep in range(EPOCHS):
            kls = []
            for k in ids[torch.randperm(len(ids), device="cuda")].split(512):
                lp, a, b, c, own, first = logp(self.net, k)
                with torch.no_grad():
                    _, a0, b0, c0, _, _ = logp(self.base, k)
                r = torch.exp(lp - old[k])
                gain = torch.minimum(r * adv[k], r.clamp(1 - CLIP, 1 + CLIP) * adv[k]).mean()
                pick_kl = torch.zeros(len(k), device="cuda").index_add(0, own[0], torch.where(first, 0.0, torch.exp(c0) * (c0 - c)))
                far = (torch.exp(a0) * (a0 - a) + torch.exp(b0) * (b0 - b) + torch.exp(a0) * pick_kl).mean()
                loss = -gain + ANCHOR * far
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()
                kls.append(float((old[k] - lp).mean().detach()))
            kl = float(np.mean(kls))
            if kl > KL_STOP:
                break
        with torch.no_grad():
            pg = torch.cat([torch.exp(logp(self.net, k)[1]) for k in ids.split(2048)])
            fr = torch.cat([(lambda q: torch.exp(q[1]))(logp(self.base, k)) for k in ids.split(2048)])
        return {"choices": N, "unexplained": round(left, 3), "step": round(kl, 4), "passes": ep + 1, "from the start": round(float(far.detach()), 4),
                "p(move)": round(float(pg.mean()), 3), "p(move) at the start": round(float(fr.mean()), 3)}

    def save(self, path: str, heads: dict, note: dict) -> None:
        import torch
        ck = dict(self.ck)
        ck["state"] = {**self.ck["state"], **{k: v.to(self.ck["state"][k].dtype) for k, v in heads.items()}}
        ck["practice"] = note
        torch.save(ck, path)
        import shutil
        shutil.copyfile(os.path.splitext(self.model)[0] + ".env.json", os.path.splitext(path)[0] + ".env.json")


# ── the night ────────────────────────────────────────────────────────────
RATES = ("changes", "drop-outs", "hits")
BUSY, BUSY_ADD = 1.15, 0.1                                    # a net may not win by being busier than the one it started from by more than this


def too_busy(new: dict, old: dict) -> list:
    return [k for k in RATES if new[k + " a min"] > BUSY * old[k + " a min"] + BUSY_ADD]


def guard(ms: list) -> None:
    """Never practise on a mission of the final exam, nor on a copy of its recording under another name"""
    from . import scoreboard as SB
    size = lambda f: os.path.getsize(os.path.join(HERE, "recordings", f))
    hold = set(SB._holdout()["hold"]) | {s + ".jsonl" for s, _ in SB.HELD12}
    sizes = {size(f) for f in hold if os.path.exists(os.path.join(HERE, "recordings", f))}
    bad = sorted({m["recording"] for m in ms if m["recording"] in hold or size(m["recording"]) in sizes})
    if bad:
        raise RuntimeError(f"practice: held-out recordings among the missions: {bad}")


def exam(a: str, b: str, out: str, workers: int = 5) -> int:
    """The final word, fixed beforehand: B passes if it is ahead by more than 2 standard errors over the 12 missions (3 plays each,
    no trying), on at least 8 of them, and not busier than A (too_busy)"""
    from . import scoreboard as SB
    os.makedirs(os.path.join(out, "plays"))
    R, E = [], []
    for tag, net in (("a", a), ("b", b)):
        P = Players(net, workers, out)
        try:
            jobs = [{"rec": f, "k": int(k), "t0": float(x), "t1": float(y), "seed": s, "heads": None, "greedy": True, "tau": TAU0,
                           "out": os.path.join(out, "plays", f"{tag}_{f[:-6]}_m{k}_s{s}.pkl")} for f, k, x, y in SB.held_out(SB.HELD12) for s in (0, 1, 2)]
            got = P.play(jobs)
            miss = [j for j in jobs if j["out"] not in {p["job"]["out"] for p in got}]
            got += P.play(miss, 0.0) if miss else []                  # once more
        finally:
            P.close()
        R.append(got)
        E.append({(p["job"]["rec"], p["job"]["k"], p["job"]["seed"]): sum(p["parts"].values()) / p["min"] for p in got})
        print("EXAM", tag, os.path.basename(net), len(got), "plays", json.dumps(per_min(got)), flush=True)
    both = len(E[0].keys() & E[1].keys())
    if both < 36:
        print(f"EXAM INCOMPLETE: {both} of 36 pairs were played; no verdict", flush=True)
        return 1
    R = [per_min([p for p in g if (p["job"]["rec"], p["job"]["k"], p["job"]["seed"]) in E[0].keys() & E[1].keys()]) for g in R]
    by = {}
    for q in E[0]:
        if q in E[1]:
            by.setdefault(q[:2], []).append(E[1][q] - E[0][q])
    d = np.array([np.mean(v) for v in by.values()])
    se, busy = float(d.std(ddof=1) / len(d) ** .5), too_busy(R[1], R[0])
    ok = len(d) == 12 and all(len(v) == 3 for v in by.values()) and d.mean() > 2 * se and (d > 0).sum() >= 8 and not busy
    print(f"EXAM over: {'PASS' if ok else 'NO PASS'}: b ahead by {d.mean():.3f} +- {se:.3f} a minute, on {int((d > 0).sum())} of {len(d)} missions; busier in {busy or 'nothing'}", flush=True)
    return 0


def per_min(plays) -> dict:
    m = sum(p["min"] for p in plays)
    keys = sorted({k for p in plays for k in p["parts"]})
    return {**{k + " a min": round(sum(p["count"][k] for p in plays) / m, 2) for k in RATES}, "all": round(sum(sum(p["parts"].values()) for p in plays) / m, 3), **{k: round(sum(p["parts"].get(k, 0.0) for p in plays) / m, 3) for k in keys}}


def run(model: str, out: str, missions: str, hours: float = 5.0, workers: int = 5, minutes: float = 300.0, check_every: int = 6) -> int:
    import torch
    os.makedirs(os.path.join(out, "plays"))                                              # never on top of an older run
    ms = [m for m in json.load(open(missions, encoding="utf-8"))["missions"] if m["role"] == "train" and m["minutes"] >= 4]
    guard(ms)
    day = lambda m: m["recording"][9:19]                                                 # recordings of one date may overlap
    days = sorted({day(m) for m in ms}, key=lambda d: hashlib.md5(("practice" + d).encode()).hexdigest())
    tot, exam, got = sum(m["minutes"] for m in ms), set(), 0.0
    for d in days:
        w = sum(m["minutes"] for m in ms if day(m) == d)
        if got + w <= 0.22 * tot:
            exam.add(d)
            got += w
    test, prac = [m for m in ms if day(m) in exam], [m for m in ms if day(m) not in exam]
    print(f"practice: {len(prac)} missions {sum(m['minutes'] for m in prac):.0f} min to practise on, {len(test)} missions {got:.0f} min only to check on ({sorted(exam)})", flush=True)
    L, hist, best, t0 = Learner(model), [], None, time.time()
    P = Players(model, workers, out)
    rng = random.Random(1)

    def job(m, seed, heads, greedy, tag):
        return {"rec": m["recording"], "k": int(m["k"]), "t0": float(m["t0"]), "t1": float(m["t1"]), "seed": int(seed), "heads": heads, "greedy": greedy, "tau": L.tau,
                "out": os.path.join(out, "plays", f"{tag}_{m['recording'][:-6]}_m{m['k']}_s{seed}.pkl")}

    def check(it, hp):
        got_ = P.play([job(m, s, hp, True, f"c{it:03d}") for m in test for s in (0, 1)])
        r = per_min(got_)
        r["each"] = {f"{p['job']['rec']}_{p['job']['k']}_{p['job']['seed']}": round(sum(p["parts"].values()) / p["min"], 3) for p in got_}
        return r
    try:
        c0 = check(0, None)
        print("CHECK start", json.dumps({k: v for k, v in c0.items() if k != "each"}), flush=True)
        best = (0.0, 0, L.heads())
        base, todo, it = {}, [], 0
        hist.append({"round": 0, "check": c0})
        over = lambda: (time.time() - t0) / 3600 >= hours or os.path.exists(os.path.join(out, "STOP"))
        while not over():
            it += 1
            L.tau = TAU0 + (TAU1 - TAU0) * min(1.0, (time.time() - t0) / 3600 / hours)
            hp = os.path.join(out, "heads.pt")
            torch.save(L.heads(), hp)
            batch, mins = [], 0.0
            while mins < minutes:
                if not todo:
                    todo = prac[:]
                    rng.shuffle(todo)
                m = todo.pop()
                batch.append(m)
                mins += m["minutes"]
            t1 = time.time()
            plays = P.play([job(m, 1000 * it + i, hp, False, f"r{it:03d}") for i, m in enumerate(batch)])
            for p in plays:                                                              # against its own first time on the same mission
                base.setdefault((p["job"]["rec"], p["job"]["k"]), sum(p["parts"].values()) / p["min"])
            up = float(np.mean([sum(p["parts"].values()) / p["min"] - base[p["job"]["rec"], p["job"]["k"]] for p in plays]))
            t2 = time.time()
            info = L.learn(plays)
            row = {"round": it, "points": per_min(plays), "over its first time": round(up, 3), **info, "play s": round(t2 - t1), "learn s": round(time.time() - t2)}
            print("ROUND", json.dumps(row), flush=True)
            for p in plays:
                os.remove(p["job"]["out"])
            if it % check_every == 0 or over():
                torch.save(L.heads(), hp)
                c = check(it, hp)
                row["check"] = c
                by = {}
                for k in c["each"]:                                                      # per mission, its two plays together
                    if k in c0["each"]:
                        by.setdefault(k.rsplit("_", 1)[0], []).append(c["each"][k] - c0["each"][k])
                d = np.array([np.mean(v) for v in by.values()])
                gain, se = float(d.mean()), float(d.std(ddof=1) / len(d) ** .5)
                print(f"CHECK {it}", json.dumps({k: v for k, v in c.items() if k != "each"}), f"| better than the start by {gain:.3f} +- {se:.3f} a minute, {int((d > 0).sum())} of {len(d)} missions; busier in {too_busy(c, c0) or 'nothing'}", flush=True)
                L.save(os.path.join(out, f"net_{it:03d}.pt"), L.heads(), {"round": it, "check": c["all"], "start": c0["all"]})
                if gain > max(2 * se, best[0]) and not too_busy(c, c0):
                    best = (gain, it, L.heads())
                    L.save(os.path.join(out, "best.pt"), best[2], {"round": it, "check": best[0], "start": c0["all"]})
            hist.append(row)
            json.dump(hist, open(os.path.join(out, "history.json"), "w"), indent=1)
    finally:
        P.close()
    print("PRACTICE over: best", best[1], best[0], "start", c0["all"], flush=True)
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    opt = lambda n, d: type(d)(a[a.index(n) + 1]) if n in a else d
    if a[:1] == ["worker"]:
        worker(a[1])
    elif a[:1] == ["exam"]:
        sys.exit(exam(a[1], a[2], a[3], opt("--workers", 5)))
    elif a[:1] == ["run"]:
        sys.exit(run(a[1], a[2], opt("--missions", ""), opt("--hours", 5.0), opt("--workers", 5), opt("--minutes", 300.0), opt("--check", 6)))
    else:
        print(__doc__)
