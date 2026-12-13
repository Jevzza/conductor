"""Live status for the training dashboard (review/nn.html, served by the review server).

Jobs call these; everything lands in review/nn/status.json (atomic, at most ~2 writes/s). The page polls it.

  D = Dash("selftrain", phases=["judge", "replay", "self-play", "director", "gate"])
  D.phase("judge", total=600, unit="steps");  D.step(n, loss=...);  D.kpi("candidates/s", 11700)
  D.loss("judge", step, value);  D.sample({...});  D.net(model, x, m);  D.gate({...});  D.done()
"""
from __future__ import annotations

import json
import os
import subprocess
import time

from .seam import HERE

DIR = os.path.join(HERE, "review", "nn")
PATH = os.path.join(DIR, "status.json")


class Dash:
    def __init__(self, job: str, phases: list[str]):
        os.makedirs(DIR, exist_ok=True)
        self.s = {"job": job, "started": time.time(), "updated": time.time(), "running": True,
                  "phases": [{"name": p, "state": "todo", "detail": "", "secs": None} for p in phases],
                  "phase": None, "progress": None, "kpis": {}, "losses": {}, "sample": None, "net": None,
                  "gate": None, "log": [], "gpu": None}
        self._t = 0.0
        self._gpu_t = 0.0
        self._p0 = None
        self.flush(True)

    # ── phases / progress ──
    def phase(self, name: str, total: int | None = None, unit: str = "", detail: str = ""):
        now = time.time()
        for p in self.s["phases"]:
            if p["state"] == "active":
                p["state"], p["secs"] = "done", round(now - self._p0, 1) if self._p0 else None
            if p["name"] == name:
                p["state"], p["detail"] = "active", detail
        self._p0 = now
        self.s["phase"] = name
        self.s["progress"] = {"done": 0, "total": total, "unit": unit, "eta_s": None}
        self.s["stage"] = {"title": name, "sub": detail, "bars": [], "feed": [], "spark": {}}
        self.log(f"{name}: started" + (f" ({detail})" if detail else ""))
        self.flush(True)

    def detail(self, text: str):
        for p in self.s["phases"]:
            if p["name"] == self.s["phase"]:
                p["detail"] = text
        self.flush()

    def step(self, done: int, **kpis):
        pr = self.s["progress"]
        if pr is not None:
            pr["done"] = done
            if pr["total"] and done > 0 and self._p0:
                el = time.time() - self._p0
                pr["eta_s"] = round(el / done * (pr["total"] - done), 1)
        self.s["kpis"].update({k: v for k, v in kpis.items()})
        self.flush()

    def kpi(self, name: str, value):
        self.s["kpis"][name] = value
        self.flush()

    def loss(self, series: str, step: int, value: float):
        L = self.s["losses"].setdefault(series, [])
        L.append([int(step), round(float(value), 5)])
        if len(L) > 600:                                 # keep the page light: thin the older half
            self.s["losses"][series] = L[: len(L) // 2: 2] + L[len(L) // 2:]
        self.flush()

    # ── "right now" panel: what the current stage is chewing on ──
    def _st(self):
        return self.s.setdefault("stage", {"title": self.s.get("phase") or "", "sub": "", "bars": [], "feed": [], "spark": {}})

    def stage(self, sub: str | None = None, bars: list | None = None, bars_title: str | None = None):
        """sub = one line of what is happening; bars = [(label, 0..1, shown value)] breakdown."""
        st = self._st()
        if sub is not None:
            st["sub"] = sub
        if bars is not None:
            st["bars"] = [[str(l), max(0.0, min(1.0, float(f))), str(v)] for l, f, v in bars]
        if bars_title is not None:
            st["bars_title"] = bars_title
        self.flush()

    def feed(self, line: str):
        """Newest-first stream of concrete things the stage just did."""
        st = self._st()
        st["feed"] = ([time.strftime("%H:%M:%S ") + line] + st["feed"])[:14]
        self.flush()

    def spark(self, name: str, value: float, x: float | None = None):
        """A live line chart in the panel (x defaults to seconds since the stage started)."""
        st = self._st()
        L = st["spark"].setdefault(name, [])
        L.append([round(x if x is not None else time.time() - (self._p0 or time.time()), 2), round(float(value), 4)])
        if len(L) > 300:
            st["spark"][name] = L[: len(L) // 2: 2] + L[len(L) // 2:]
        self.flush()

    def sample(self, d: dict):
        self.s["sample"] = d
        self.flush()

    def models(self, rows: list[dict]):
        """[{name, params, role, note}] - every network in this job, what it is for, how big it is."""
        self.s["models"] = rows
        self.flush(True)

    def gate(self, d: dict):
        self.s["gate"] = d
        self.flush(True)

    def log(self, line: str):
        self.s["log"] = (self.s["log"] + [time.strftime("%H:%M:%S ") + line])[-40:]
        self.flush()

    def net(self, model, x, m, *extra, n_show: int = 12):
        """Live picture of the network on one example: per layer, the first n_show units' mean |activation| and
        the weights between shown units of consecutive linear layers."""
        import torch
        acts, names = [], []
        hooks = []

        def grab(name):
            def f(_, __, out):
                o = out[0] if isinstance(out, tuple) else out
                if torch.is_tensor(o):
                    v = o.detach().float()
                    v = v.abs().mean(dim=tuple(range(v.dim() - 1))) if v.dim() > 1 else v.abs()
                    acts.append(v[:n_show].tolist())
                    names.append(name)
            return f
        for name, mod in model.named_children():
            hooks.append(mod.register_forward_hook(grab(name)))
        try:
            with torch.no_grad():
                out = model(x, m, *extra)
        finally:
            for h in hooks:
                h.remove()
        lin = [p for n, p in model.named_parameters() if p.dim() == 2]
        W = []
        for p in lin[:4]:
            w = p.detach().float()[:n_show, :n_show].abs()
            W.append((w / (w.max() + 1e-9)).round(decimals=3).tolist())
        inp = x.detach().float()[0].abs().mean(0)[:n_show].tolist()
        o = out[0] if isinstance(out, tuple) else out
        if o.dim() > 1:
            probs = torch.softmax(o.detach().float()[0], -1).tolist()
        elif o.numel() > 1:                                   # one score per candidate move: softmax over the moves
            probs = torch.softmax(o.detach().float(), -1).tolist()
        else:
            probs = None
        self.s["net"] = {"layers": [{"name": "input", "act": inp}] + [{"name": n, "act": a} for n, a in zip(names, acts)],
                         "weights": W, "out": probs,
                         "params": int(sum(p.numel() for p in model.parameters()))}
        self.flush()

    def done(self, ok: bool = True):
        now = time.time()
        for p in self.s["phases"]:
            if p["state"] == "active":
                p["state"], p["secs"] = "done" if ok else "failed", round(now - self._p0, 1) if self._p0 else None
        self.s["running"] = False
        self.log("finished" if ok else "stopped with an error")
        self.flush(True)

    # ── io ──
    def _gpu(self):
        if time.time() - self._gpu_t < 3:
            return
        self._gpu_t = time.time()
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
            u, t, g = [int(v) for v in out.split(",")]
            import torch
            mine = round(torch.cuda.memory_reserved() / 2**20) if torch.cuda.is_available() else 0
            self.s["gpu"] = {"used_mb": u, "total_mb": t, "util": g, "this_job_mb": mine}
        except Exception:
            pass

    def flush(self, force: bool = False):
        now = time.time()
        if not force and now - self._t < 0.5:
            return
        self._t = now
        self._gpu()
        self.s["updated"] = now
        tmp = PATH + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.s, f)
            os.replace(tmp, PATH)
        except OSError:
            pass                                          # the page may be reading it; next write wins
