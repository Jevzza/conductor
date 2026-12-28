"""Shadow replay: what the Conductor net would have played in a mission you just played (2026-12-09).

Nothing runs while you play. Afterwards, the mission's log is replayed: every 2 s the net sees the game so far
(past only, as live) and what IT has been playing, renders its candidate moves on the GPU, and decides
(move-now head over its calibrated threshold, 8 s cooldown, best-scored move). Its choices build its own
soundtrack, rendered from the stems next to what the current system played, for an A/B listen:

  review/shadow.html  (review server, port 8768)  A = what played, B = Conductor net, decisions listed with times

  python -m conductor.nn.shadow [recording-file-name-or-index] [songs per decision]
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time

import numpy as np

from .seam import HERE
from .decisions import TMAX, TICK, _action, _game

OUT = os.path.join(HERE, "review", "shadow")
INDEX = os.path.join(OUT, "index.json")


def _load_net(device="cuda"):
    """The shipped net on `device` (live: gpu.device(); the shadow replay and training: the graphics card)."""
    import torch
    from . import conductor_net as CN
    ck = torch.load(os.environ.get("CONDUCTOR_MODEL") or CN.MODEL, map_location="cpu", weights_only=False)   # override: compare nets
    go_e = "move2.0.weight" in ck["state"]                  # 2026-12-19: trained with the two-part target (CONDUCTOR_TGT_GO):
    net = CN.conductor_net(ck["F"], ne=ck.get("ne", 5), go_e=go_e).to(device)   # its move-now output has a second head
    net.load_state_dict(ck["state"], strict=False)          # older nets have no stem head
    net.eval()
    net.go_ = int(ck.get("go") or 0)                        # ... and it is that output that says "move now" (net_director)
    net.fore = int(ck.get("fore") or 0)
    net.free = bool(ck.get("free"))                         # plays without rules on top (nn/feedback.py)
    net.tiers = bool(ck.get("tiers"))                       # plays its own layers / inserts (nn/tiers.py)
    net.end_ = int(ck.get("end") or 0)                      # 2026-12-18: knows the mission end (nn/mission_end.py), last inputs
    net.state_ = int(ck.get("nst") or 0)                    # 2026-12-19: sees its own state (nn/state_in.py), after the mission end
    net.air_ = int(ck.get("air") or 0)                      # 2026-12-19: sees airlocks / the start zone (nn/airlock.py), the very last
    net.ne_, net.has_stems = ck.get("ne", 5), bool(ck.get("stems"))
    from . import net_ear as NH
    net.ear_ = NH.load(device, ck)                          # 2026-12-25: its own hearing of the joins, inside its own file (None: it has none)
    return net, ck["mu"].to(device), ck["sd"].to(device), float(ck["theta"]), float(ck.get("cooldown", CN.COOLDOWN))


def _real_timeline(rows, meta):
    """What the current system played, as segments in mission seconds."""
    from ..moments import STEP
    segs, run = [], None
    for q in rows:
        if q["key"] is None or q["pos"] is None or q["key"] not in meta:
            run = None
            continue
        if run is not None and q["key"] == run["key"] and abs((q["pos"] - q["t"]) - (run["at"] - run["t0"])) < 0.5:
            run["t1"] = q["t"] + STEP
        else:
            run = {"key": q["key"], "t0": q["t"], "t1": q["t"] + STEP, "at": float(q["pos"])}
            segs.append(run)
    return segs


def _shift(s, dt):
    """Segment moved by dt seconds (song position at each moment unchanged)."""
    s = dict(s, t0=s["t0"] + dt, t1=s["t1"] + dt)
    if s.get("gains"):
        s["gains"] = {k: [(t + dt, g) for t, g in v] for k, v in s["gains"].items()}
    return s


def _window(segs, w0, w1):
    """Segments overlapping [w0, w1), clipped to start no earlier than w0, in window time (0 = w0)."""
    out = []
    for s in segs:
        if s["t1"] + s.get("fade_out", 0.0) <= w0 or s["t0"] - s.get("fade_in", 0.0) >= w1:
            continue
        c = dict(s)
        if c["t0"] < w0 and c.get("fade_in", 0.0) <= 0:
            c["at"] = c["at"] + (w0 - c["t0"]) * c.get("rate", 1.0)
            c["t0"] = w0
        out.append(_shift(c, -w0))
    return out


def _render(segs, t_start, t_end, path):
    """Mission-long render in 30 s windows -> mp3."""
    import torch
    from . import wave as Wv
    parts = []
    for w0 in np.arange(t_start, t_end, 30.0):
        win = _window(segs, w0, w0 + 30.0)
        if win:
            parts.append(Wv.render_batch([win], 30.0)[0].cpu().numpy())
        else:
            parts.append(np.zeros(int(30.0 * Wv.SR), np.float32))
        Wv._W.clear() if len(Wv._W) > 24 else None
    y = np.concatenate(parts)
    y = y / max(1e-6, float(np.abs(y).max())) * 0.89
    hop = int(0.5 * Wv.SR)
    n_ = len(y) // hop
    rms = np.sqrt((y[:n_ * hop].reshape(n_, hop) ** 2).mean(1) + 1e-10)
    loud = np.round(20 * np.log10(rms), 1).tolist()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(Wv.SR), "-ac", "1", "-i", "-",
                    "-b:a", "160k", path], input=y.astype(np.float32).tobytes(), check=True)
    del torch
    return loud


def _lanes(segs, t_start, t_end, meta):
    """2026-12-10 page: what a side plays, as songs [t0, t1, key, title, at] and song parts [t0, t1, role, energy]
    (mission seconds from t_start). A segment's audible span is t0-fade_in .. t1, its song position at + (t - t0)."""
    from . import gpu_routes as GR
    st_all = GR.struct()
    songs, parts = [], []
    for sg in sorted(segs, key=lambda q: q["t0"]):
        a, b = max(t_start, sg["t0"]), min(t_end, sg["t1"])
        if b <= a:
            continue
        k, rate = sg["key"], sg.get("rate", 1.0)
        pa = sg["at"] + (a - sg["t0"]) * rate
        songs.append([round(a - t_start, 2), round(b - t_start, 2), k, (meta.get(k) or {}).get("title", k), round(pa, 1),
                      round(float((meta.get(k) or {}).get("len") or 0), 1)])
        st = st_all.get(k)
        if not st:
            continue
        for s0, s1, role, e in st["sec"]:
            u0, u1 = sg["t0"] + (s0 - sg["at"]) / rate, sg["t0"] + (s1 - sg["at"]) / rate   # section in mission time
            u0, u1 = max(a, u0), min(b, u1)
            if u1 > u0:
                parts.append([round(u0 - t_start, 2), round(u1 - t_start, 2), role, round(e, 2)])
    return {"songs": songs, "parts": parts}


def _tele(rows, t_start):
    """Mission telemetry once a second: [t, state, combat, objective, enemies within 20 m, kills, rest]."""
    out, nxt = [], -1.0
    for q in rows:
        t = q["t"] - t_start
        if t < 0 or t < nxt:
            continue
        nxt = t + 1.0
        out.append([round(t, 1), q.get("game"), q.get("combat"), q.get("obj"), round(float(q.get("foe20") or 0), 1),
                    round(float(q.get("kills") or 0), 1), bool(q.get("rest"))])
    return out


def run(which=None, k_songs: int = 5, every_s: float = 2.0) -> dict:
    import torch
    from . import conductor_net as CN
    from . import gpu_render as G
    from . import selftrain as ST
    from ..moments import _strip, PRE_S, STEP
    from .gpu import release
    DEC = CN.DEC
    meta = CN._meta()
    miss = ST.missions(None)
    recs = []
    for n, _ in miss:
        if n not in recs:
            recs.append(n)
    rec = recs[int(which)] if which is not None and str(which).isdigit() else (which or recs[0])
    spans = [rows for n, rows in miss if n == rec]
    if not spans:
        raise SystemExit(f"no replayable mission in {rec} (needs enemy telemetry)")
    net, mu, sd, theta, cooldown = _load_net()
    NG = 18
    past = torch.ones(TMAX, mu.shape[0], device="cuda")
    past[int(DEC / TICK) + 1:, :NG] = 0.0
    cal = torch.tensor(ST._calib()).cuda()
    rng = random.Random(0)
    os.makedirs(OUT, exist_ok=True)
    index = json.load(open(INDEX, encoding="utf-8")) if os.path.exists(INDEX) else []
    made = []
    a = int(PRE_S / STEP)
    for si, rows in enumerate(spans):
        real = _real_timeline(rows, meta)
        if not real:
            continue
        t_start, t_end = real[0]["t0"], rows[-1]["t"]
        sim = [dict(real[0], t1=1e9)]                    # the net starts on the song the mission started with
        decisions, last_move, game_tl, stems_tl = [], -1e9, [], []
        song_key, song_t0 = real[0]["key"], t_start                 # when the net's current song started
        t0w = time.time()
        for i in range(a + 1, len(rows) - 1, max(1, int(round(every_s / STEP)))):
            t = rows[i]["t"]
            if t < t_start + 1.0:
                continue
            c0 = t - DEC                                  # clip time 0 in mission seconds
            win = _window(sim, c0, t + 1e4)
            if not win or any(s["t0"] > DEC + 1e-6 for s in win):
                continue                                  # its last move is still landing
            now = [s for s in win if s["t0"] <= DEC < s["t1"]]
            if not now:
                continue
            cur = now[-1]
            pre = [dict(s, t1=min(s["t1"], DEC)) for s in win if s is not cur and s["t0"] < DEC]
            if cur["key"] not in meta:
                continue
            strip = _strip(rows, i, [])
            m = {"game": _game(strip, TMAX), "T": min(TMAX, len(strip["t"])), "key": cur["key"], "pre": pre,
                 "cur": {k: v for k, v in cur.items() if k in ("key", "t0", "at", "gains", "rate")},
                 "pdec": cur["at"] + (DEC - cur["t0"]) * cur.get("rate", 1.0)}
            if cur["key"] != song_key:
                song_key, song_t0 = cur["key"], t
            m["song_s"] = t - song_t0
            cands = CN.candidates(m, k_songs, rng)
            A = len(cands)
            P = G.render_batch([c[1] for c in cands], 30.5)
            H = G.features_batch(P, TMAX)
            zh = None if net.ear_ is None else CN.NH.hear(net.ear_, P, cands)
            del P
            H[..., :5] = H[..., :5] * cal[:, 0] + cal[:, 1]
            live = (torch.arange(TMAX, device="cuda") < m["T"])
            H[..., 5] = live.float()
            H[..., :5] *= live[None, :, None].float()
            act = torch.tensor(np.stack([_action(c[2], c[3], "", TMAX) for c in cands])).cuda()
            game = torch.tensor(m["game"]).cuda()[None].expand(A, -1, -1)
            x = torch.cat([game, act, H], -1)
            mk = live[None].expand(A, -1)
            e = CN.with_ear(torch.tensor(CN.e_rows(m, cands, net.ne_)).cuda(), zh, net.ne_)
            with torch.no_grad():
                if net.has_stems:
                    sc, ml, sg = net(((x - mu) / sd) * mk[..., None] * past, mk, e, stems=True)
                else:
                    sc, ml = net(((x - mu) / sd) * mk[..., None] * past, mk, e, both=True)
                    sg = None
            sc, go = sc.float().cpu().numpy(), float(ml[0])
            if sg is not None:                                  # ride the stems of the music as it plays (keep row)
                gn = [round(float(v), 3) for v in sg[0].float().cpu()]
                stems_tl.append([round(t - t_start, 1)] + gn)
                seg_now = next((q for q in reversed(sim) if q["t0"] <= t < q["t1"]), None)
                if seg_now is not None:
                    gs = seg_now.setdefault("gains", {})
                    if all((gs.get(nm) or [(-1e9, 1)])[-1][0] <= t for nm in G.STEMS):   # not inside a drop move
                        for nm, v in zip(G.STEMS, gn):
                            pts = gs.setdefault(nm, [])
                            prev = pts[-1][1] if pts else 1.0
                            ramp = 0.5 if v < prev else 2.0       # falls fast, builds over ~2 s (set 5A)
                            pts += [(t, prev), (t + ramp, v)]
            ending = m["pdec"] > meta[cur["key"]]["len"] - 6.0     # its song is about to run out: it must move
            gate_open, lvl = CN.may_change(m), CN.past_level(m, 4.0)
            game_tl.append([round(t - t_start, 1), round(lvl, 2), bool(CN.surge(m)), bool(gate_open)])
            if (go > theta and t - last_move >= cooldown) or ending:
                if not gate_open:                   # inside the song: jumps + stem remixes only
                    sc = np.where(np.isin([c[6] for c in cands], list(CN.SONG_CHANGE)), -1e9, sc)
                k = int(np.argmax(sc[1:])) + 1
                name, segs = cands[k][0], cands[k][1]
                if name.endswith("stays)"):                # a padding slot (no jump point here): nothing happens
                    continue
                sim = [dict(s, t1=min(s["t1"], c0)) for s in sim if s["t0"] < c0] + [_shift(s, c0) for s in segs]
                sim = [s for s in sim if s["t1"] > s["t0"]]
                last_move = t
                from . import gpu_routes as GR
                st_ = GR.struct().get(cur["key"])
                due = CN.song_due(m)
                why = ("its song ran out" if ending else
                       f"song overdue ({due:+.0f} s past its length)" if due >= CN.SONG_LEEWAY else
                       f"song due ({due:+.0f} s) at a lull / part end / surge" if gate_open and due >= -CN.SONG_LEEWAY else
                       "game surged" if gate_open else f"song change not allowed ({-due:.0f} s of the song left)")
                order = [int(j) for j in np.argsort(-sc[1:])[:6] + 1]
                alts = []
                for j in order:
                    if cands[j][0] not in [x[0] for x in alts] and sc[j] > -1e8:
                        alts.append([cands[j][0], cands[j][6], round(float(sc[j]), 2)])
                decisions.append({"t": round(t - t_start, 1), "move": name, "move_now": round(go, 2),
                                  "why": why, "alts": alts[:4], "keep_score": round(float(sc[0]), 2),
                                  "pos": round(m["pdec"], 1),
                                  "part": (GR.part_at(st_, m["pdec"]) or [0, 0, None])[2] if st_ else None,
                                  "kind": cands[k][6], "level": round(lvl, 2), "gate_open": bool(gate_open),
                                  "song_s": round(m["song_s"], 1),
                                  "forced": bool(ending and not go > theta),
                                  "title": meta[cands[k][5]]["title"] if cands[k][5] in meta else meta[cur["key"]]["title"]})
            if len(decisions) and len(decisions) % 10 == 0 and decisions[-1]["t"] == round(t - t_start, 1):
                print(f"{t - t_start:.0f}s: {len(decisions)} moves ({time.time() - t0w:.0f}s)", flush=True)
        tag = f"{rec.replace('.jsonl', '')}_{si}"
        loud_a = _render(real, t_start, t_end, os.path.join(OUT, tag + "_played.mp3"))
        loud_b = _render(sim, t_start, t_end, os.path.join(OUT, tag + "_net.mp3"))
        item = {"id": tag, "recording": rec, "mission": si, "minutes": round((t_end - t_start) / 60, 1),
                "played": f"shadow/{tag}_played.mp3", "net": f"shadow/{tag}_net.mp3", "decisions": decisions, "game": game_tl,
                "played_changes": [[round(b["t0"] - t_start, 1), a["key"] != b["key"]] for a, b in zip(real, real[1:])
                                   if b["t0"] > t_start],
                "made": time.strftime("%Y-%m-%d %H:%M"), "theta": theta,
                "net_lanes": _lanes(sim, t_start, t_end, meta), "played_lanes": _lanes(real, t_start, t_end, meta),
                "tele": _tele(rows, t_start), "loud": {"played": loud_a, "net": loud_b, "hop": 0.5}, "stems": stems_tl,
                "model": os.path.basename(os.environ.get("CONDUCTOR_MODEL") or CN.MODEL)}
        index = [it for it in index if it["id"] != tag] + [item]
        made.append({"id": tag, "minutes": item["minutes"], "moves": len(decisions),
                     "forced (song ran out)": sum(d["forced"] for d in decisions)})
    json.dump(index, open(INDEX, "w", encoding="utf-8"), indent=1)
    del net
    release(G)
    return {"recording": rec, "missions": made, "page": "shadow.html"}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    a = sys.argv[1:]
    from .gpu import job
    with job("shadow replay", need_mb=3000):
        print(json.dumps(run(a[0] if a else None, int(a[1]) if len(a) > 1 else 5), indent=1))
