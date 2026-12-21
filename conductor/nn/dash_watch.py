"""Machine watcher for the training dashboard (2026-12-11).

Runs beside a training job (never inside it) and writes review/nn/sys.json every 2 s: system RAM, the job's own RAM,
CPU, disk reads/writes, GPU load and VRAM, plus a plain-words read of what the job is doing right now from those
signals (GPU busy / Python on the CPU / writing to disk / waiting) next to the job's own phase. The page polls it.

  python -m conductor.nn.dash_watch            # follows conductor_net / selftrain jobs; exits 5 min after the last one
"""
from __future__ import annotations

import json
import os
import subprocess
import time

import psutil

from .seam import HERE

OUT = os.path.join(HERE, "review", "nn", "sys.json")
STATUS = os.path.join(HERE, "review", "nn", "status.json")
LOGS = [os.path.join(HERE, "cache", "nn", f) for f in ("pass16_chain.log",)]
MATCH = ("conductor.nn.conductor_net", "conductor.nn.selftrain", "conductor.net_director snippet")
EVERY = 2.0
HISTF = os.path.join(HERE, "review", "nn", "phase_hist.json")
# seconds per phase, last seen (seeded from the 2026-12-11 pass 9 run); updated as phases finish
SEED = {"teacher (judge)": 106, "replay missions": 137, "song intensity maps": 30, "render candidates": 1475,
        "Conductor net": 1200, "gate": 60}
AFTER_S = 150                                           # chain after the job: gate compare, 2 live-path renders, ticks
HIST = 600


def _job():
    best = None
    for p in psutil.process_iter(["pid", "name", "cmdline", "create_time"]):
        try:
            cl = " ".join(p.info["cmdline"] or [])
            if (p.info["name"] or "").lower().startswith("python") and any(m in cl for m in MATCH):
                if best is None or p.info["create_time"] > best.info["create_time"]:
                    best = p
        except (psutil.Error, TypeError):
            continue
    return best


def _gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        u, used, tot, pw, tc = [v.strip() for v in out.splitlines()[0].split(",")]
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=5).stdout
        per = {}
        for ln in apps.splitlines():
            a = [v.strip() for v in ln.split(",")]
            if len(a) == 2 and a[1].isdigit():
                per[int(a[0])] = int(a[1])
        f = lambda v: float(v) if v.replace(".", "", 1).isdigit() else None
        return {"util": f(u), "used_mb": f(used), "total_mb": f(tot), "power_w": f(pw), "temp_c": f(tc), "per_pid": per}
    except Exception:
        return None


def _tail(path, n=4):
    try:
        with open(path, "rb") as fh:
            fh.seek(max(0, os.path.getsize(path) - 4000))
            return [l.decode("utf-8", "replace") for l in fh.read().splitlines()[-n:]]
    except OSError:
        return []


def _doing(g, cpu, wr, rd, ncpu):
    """Plain words from the signals: everything the job is spending this moment on."""
    gu = (g or {}).get("util") or 0
    busy = []
    if gu >= 40:
        busy.append(("GPU working", f"GPU {gu:.0f}% busy"))
    elif gu >= 10:
        busy.append(("GPU, light", f"GPU {gu:.0f}%"))
    if cpu >= 60:
        busy.append(("Python on the CPU", f"{cpu / 100:.1f} cores (building moves / encoding / feeding the GPU)"))
    if rd > 30e6:
        busy.append(("reading from disk", f"{rd / 1e6:.0f} MB/s in (song spectrograms / cache)"))
    if wr > 30e6:
        busy.append(("writing to disk", f"{wr / 1e6:.0f} MB/s out (render cache / model files)"))
    if not busy:
        return "waiting", "GPU and CPU quiet (polite pause for Parsec, or a sync)"
    return " + ".join(b[0] for b in busy), " · ".join(b[1] for b in busy)


def _secs(hist, name):
    """Past lengths of a phase (newest last): from history, else the seed."""
    v = hist.get(name)
    if isinstance(v, (int, float)):
        v = [v]
    return list(v or []) or ([SEED[name]] if name in SEED else [300])


def _fmt(s):
    s = max(0, int(s))
    return f"{s} s" if s < 90 else f"{s / 60:.0f} min" if s < 5400 else f"{s / 3600:.1f} h"


def _eta(st, hist, now, rec):
    """Whole-job ETA as a range, with what each part is based on. Gets tighter as the job reports progress and as
    finished phases add to the history (last 5 runs per phase)."""
    ph = st.get("phases") or []
    act = next((i for i, p in enumerate(ph) if p["state"] == "active"), None)
    if act is None or not st.get("running"):
        return None
    key = (st.get("started"), )
    for p in ph:                                          # record each finished phase once per job
        if p["state"] == "done" and p.get("secs") and (key, p["name"]) not in rec:
            rec.add((key, p["name"]))
            hist[p["name"]] = (_secs(hist, p["name"]) if p["name"] in hist else [])[-4:] + [p["secs"]]
    name = ph[act]["name"]
    t0 = None
    for ln in reversed(st.get("log") or []):             # "HH:MM:SS <phase>: started"
        if ln[9:].startswith(name + ": started"):
            h, m, s_ = (int(v) for v in ln[:8].split(":"))
            lt = time.localtime(now)
            t0 = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, h, m, s_, 0, 0, -1))
            if t0 > now + 60:
                t0 -= 86400
            break
    el = now - t0 if t0 else 0.0
    pr = st.get("progress") or {}
    quiet = now - (st.get("updated") or now)
    done, tot = pr.get("done") or 0, pr.get("total") or 0
    past = _secs(hist, name)
    lines = []
    if done > 0 and tot and done < tot - 1:
        frac = done / tot
        rate = el / done
        cur = rate * (tot - done) - min(quiet, rate * (tot - done) * 0.9)   # time since its last report already passed
        spread = 0.5 * (1 - frac) + 0.05
        lo, hi, conf = cur * (1 - spread), cur * (1 + spread), "measured" if frac > 0.2 else "rough"
        lines.append(f"{name}: {done:,}/{tot:,} {pr.get('unit', '')} ({100 * frac:.0f}%) in {_fmt(el)} -> "
                     f"{rate:.2f} s per {pr.get('unit', 'step').rstrip('s')}; {_fmt(cur)} left (measured from this run)")
        if quiet > 30:
            lines.append(f"  last report {_fmt(quiet)} ago (it reports every few hundred {pr.get('unit', 'steps')}; the next one sharpens this)")
    else:
        usual = sorted(past)[len(past) // 2]
        cur = max(0.0, usual - el)
        lo, hi = max(0.0, min(past) - el), max(past) * (1.0 if len(past) > 2 else 1.6) - el
        conf = "guess"
        lines.append(f"{name}: running {_fmt(el)}, no progress reported yet - guessing from past runs: "
                     + ", ".join(_fmt(v) for v in past) + f" -> about {_fmt(cur)} left")
        if hi < 0:
            lo, hi, cur = 0.0, 300.0, 120.0
            lines.append(f"  already longer than any past run ({_fmt(max(past))}) - it may be stalled; check 'what it's doing'")
    rest = []
    for p in ph[act + 1:]:
        if p["state"] != "todo":
            continue
        v = _secs(hist, p["name"])
        rest.append((p["name"], sorted(v)[len(v) // 2], min(v), max(v) * (1.0 if len(v) > 2 else 1.6), len(v) if p["name"] in hist else 0))
    for n, med, a, b_, k in rest:
        lines.append(f"then {n}: ~{_fmt(med)} (" + (f"{k} past run{'s' if k > 1 else ''}, {_fmt(a)}-{_fmt(b_)}" if k else "default, never timed yet") + ")")
    lines.append(f"then live-path renders + ticks: ~{_fmt(AFTER_S)} (fixed estimate)")
    total = cur + sum(r[1] for r in rest) + AFTER_S
    tlo = lo + sum(r[2] for r in rest) + AFTER_S * 0.7
    thi = hi + sum(r[3] for r in rest) + AFTER_S * 1.5
    at = lambda x: time.strftime("%H:%M", time.localtime(now + x))
    return {"total_s": round(total), "at": at(total), "range": [at(tlo), at(thi)], "conf": conf, "phase": name,
            "phase_left_s": round(cur), "lines": lines}


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    hist, last_seen, proc, prev = [], time.time(), None, None
    try:
        phist = json.load(open(HISTF, encoding="utf-8"))
    except (OSError, ValueError):
        phist = {}
    seen = set()
    ncpu = psutil.cpu_count() or 1
    psutil.cpu_percent()
    while True:
        t = time.time()
        if proc is None or not proc.is_running():
            proc, prev = _job(), None
        vm = psutil.virtual_memory()
        job = None
        if proc is not None:
            try:
                kids = [proc] + proc.children(recursive=True)
                rss = sum(k.memory_info().rss for k in kids if k.is_running())
                io = proc.io_counters()
                cpu = proc.cpu_percent()
                wr = rd = 0.0
                if prev is not None:
                    dt = max(1e-3, t - prev[0])
                    wr, rd = (io.write_bytes - prev[1]) / dt, (io.read_bytes - prev[2]) / dt
                prev = (t, io.write_bytes, io.read_bytes)
                job = {"pid": proc.pid, "cmd": " ".join(proc.cmdline()[2:])[:160], "rss_mb": round(rss / 2 ** 20),
                       "cpu_cores": round(cpu / 100, 2), "threads": proc.num_threads(), "write_mbs": round(wr / 1e6, 1),
                       "read_mbs": round(rd / 1e6, 1), "running_s": round(t - proc.create_time())}
                last_seen = t
            except psutil.Error:
                proc = None
        g = _gpu()
        if job and g:
            job["vram_mb"] = g["per_pid"].get(job["pid"])
        doing = _doing(g, job["cpu_cores"] * 100 if job else 0, (job or {}).get("write_mbs", 0) * 1e6,
                       (job or {}).get("read_mbs", 0) * 1e6, ncpu) if job else ("no training job", "")
        st = {}
        try:
            st = json.load(open(STATUS, encoding="utf-8"))
        except (OSError, ValueError):
            pass
        stage = st.get("stage") or {}
        eta = _eta(st, phist, t, seen) if job else None
        if eta:
            try:
                json.dump(phist, open(HISTF, "w", encoding="utf-8"))
            except OSError:
                pass
        hist.append([round(t), round(vm.used / 2 ** 30, 2), round((job or {}).get("rss_mb", 0) / 1024, 2),
                     round((g or {}).get("used_mb") or 0) / 1024, (g or {}).get("util") or 0])
        del hist[:-HIST]
        out = {"t": t, "ram": {"used_gb": round(vm.used / 2 ** 30, 1), "total_gb": round(vm.total / 2 ** 30, 1),
                               "pct": vm.percent},
               "cpu_pct_all": psutil.cpu_percent(), "cores": ncpu, "gpu": {k: v for k, v in (g or {}).items() if k != "per_pid"},
               "job": job, "eta": eta, "doing": doing[0], "doing_why": doing[1],
               "phase": st.get("phase"), "phase_sub": stage.get("sub"), "feed": (stage.get("feed") or [])[-1:],
               "job_reported_s_ago": round(t - st["updated"]) if st.get("updated") else None,
               "progress": st.get("progress"), "chain": sum((_tail(p) for p in LOGS), []), "hist": hist}
        tmp = OUT + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(out, fh)
            os.replace(tmp, OUT)
        except OSError:
            pass
        if job is None and t - last_seen > 300:
            break
        time.sleep(max(0.2, EVERY - (time.time() - t)))


if __name__ == "__main__":
    main()
