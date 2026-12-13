"""Does a shadow replay give the music we're after? (2026-12-09)

The user's target, measured on the net's soundtrack (B) next to what actually played (A):
  1. it mostly stays in the song and reacts inside it (jump points, its own build-ups, stem remixes);
  2. song changes only when the song is due (near/over its length, at a lull / part end / surge) or ran out -
     as often as songs end, never cutting one short - and always real blends;
  3. every change sounds natural (SeamNet, the seam teacher, on the rendered audio around each change);
  4. the music follows the game: loudness tracks the game's intensity, and rises within seconds of a surge.

    python -m conductor.nn.shadow_check [mission id prefix]   -> review/shadow/check.json (+ printed)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

from .seam import HERE

OUT = os.path.join(HERE, "review", "shadow")
INDEX = os.path.join(OUT, "index.json")
CHECK = os.path.join(OUT, "check.json")
IN_SONG = ("keep", "stem remix", "jump point", "own build/bridge")


def _mel(path):
    """(F, 80) power mel of an mp3 at the SeamNet front end's settings, on the GPU."""
    import torch
    import torchaudio
    from .seam import SR, HOP, N_MELS
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True).stdout
    y = torch.from_numpy(np.frombuffer(raw, np.float32).copy()).cuda()
    mel = torchaudio.transforms.MelSpectrogram(SR, n_fft=2048, hop_length=HOP, n_mels=N_MELS, power=2.0).cuda()
    return mel(y).T.contiguous()


def _seams(net, P, times):
    from . import conductor_net as CN
    from . import gpu_render as G
    if not len(times):
        return np.zeros(0)
    t = [x for x in times if 3.0 < x < P.shape[0] / G.FPS - 3.0]
    if not t:
        return np.zeros(0)
    return CN.seam_scores(net, P[None].expand(len(t), -1, -1), t).float().cpu().numpy()


def _loud(P, ticks_s):
    """dB loudness per game tick (2 s), from the power mel."""
    from . import gpu_render as G
    per = int(round(2.0 * G.FPS))
    n = P.shape[0] // per
    e = P[:n * per].sum(-1).view(n, per).mean(-1)
    db = 10 * np.log10(e.cpu().numpy() + 1e-10)
    idx = np.clip((np.asarray(ticks_s) / 2.0).astype(int), 0, n - 1)
    return db[idx]


def check(prefix: str | None = None) -> dict:
    import torch
    from . import conductor_net as CN
    from .gpu import job
    idx = json.load(open(INDEX, encoding="utf-8"))
    items = [m for m in idx if "game" in m and (prefix is None or m["id"].startswith(prefix))]
    rep = {"missions": []}
    with job("shadow check"):
        sn, _ = CN._seam_net()
        tot = {"moves": 0, "in_song": 0, "song_changes": 0, "minutes": 0.0}
        all_net, all_played, gaps, joins, react = [], [], [], {}, {"net": [], "played": []}
        surge_net, surge_played, early = [], [], []
        for m in items:
            d = m["decisions"]
            kinds = [x.get("kind", "?") for x in d]
            sc = [x for x in d if x.get("kind") not in IN_SONG]
            ins = len(d) - len(sc)
            for x in sc:
                joins[x["kind"]] = joins.get(x["kind"], 0) + 1
            early += [x for x in sc if not any(w in (x.get("why") or "") for w in ("ran out", "due"))]  # "due" covers overdue
            st = sorted(x["t"] for x in sc)
            gaps += list(np.diff(st))
            at_gate = sum(1 for x in sc if x.get("gate_open") or x.get("forced"))
            Pn = _mel(os.path.join(HERE, "review", m["net"]))
            Pp = _mel(os.path.join(HERE, "review", m["played"]))
            s_net = _seams(sn, Pn, [x["t"] for x in d])
            s_pl = _seams(sn, Pp, [c[0] for c in m.get("played_changes", [])])
            all_net += list(s_net)
            all_played += list(s_pl)
            g = np.array([[x[0], x[1], x[2]] for x in m["game"]], np.float32)
            if len(g) > 10:
                ln, lp = _loud(Pn, g[:, 0]), _loud(Pp, g[:, 0])
                ok = np.isfinite(ln) & np.isfinite(lp) & (ln > -80) & (lp > -80)
                if ok.sum() > 10 and np.std(g[ok, 1]) > 0:
                    react["net"].append(float(np.corrcoef(g[ok, 1], ln[ok])[0, 1]))
                    react["played"].append(float(np.corrcoef(g[ok, 1], lp[ok])[0, 1]))
                for i in np.flatnonzero(g[:, 2] > 0):                      # surges: loudness 8 s after vs 4 s before
                    a, b = max(0, i - 2), min(len(g) - 1, i + 4)
                    surge_net.append(float(ln[b] - ln[a]))
                    surge_played.append(float(lp[b] - lp[a]))
            mins = m["minutes"]
            tot["moves"] += len(d)
            tot["in_song"] += ins
            tot["song_changes"] += len(sc)
            tot["minutes"] += mins
            rep["missions"].append({
                "id": m["id"], "minutes": mins, "moves": len(d), "moves per min": round(len(d) / max(mins, 0.1), 2),
                "in-song share of moves": round(ins / max(1, len(d)), 2), "song changes": len(sc),
                "song changes at lull/surge/end": f"{at_gate}/{len(sc)}",
                "min gap between song changes s": round(float(min(np.diff(st))), 1) if len(st) > 1 else None,
                "move kinds": {k: kinds.count(k) for k in sorted(set(kinds))},
                "seam natural (net, median logit)": round(float(np.median(s_net)), 2) if len(s_net) else None,
                "seam natural (played, median logit)": round(float(np.median(s_pl)), 2) if len(s_pl) else None,
                "loudness follows game (net corr)": round(react["net"][-1], 2) if react["net"] else None,
                "loudness follows game (played corr)": round(react["played"][-1], 2) if react["played"] else None})
        S = lambda v: round(float(np.median(v)), 2) if len(v) else None
        rep["overall"] = {
            "moves per min": round(tot["moves"] / max(tot["minutes"], 0.1), 2),
            "in-song share of moves (target: most)": round(tot["in_song"] / max(1, tot["moves"]), 2),
            "song changes per 10 min": round(10 * tot["song_changes"] / max(tot["minutes"], 0.1), 2),
            "median s between song changes (target >= ~120)": S(gaps),
            "song changes cutting a song short": [len(early), round(len(early) / max(1, tot["song_changes"]), 2)],
            "song-change joins": joins,
            "seams sound natural: net median logit vs played": [S(all_net), S(all_played)],
            "seams: share the seam teacher calls natural (>0): net vs played":
                [round(float(np.mean(np.array(all_net) > 0)), 2) if all_net else None,
                 round(float(np.mean(np.array(all_played) > 0)), 2) if all_played else None],
            "loudness follows game intensity (corr): net vs played": [S(react["net"]), S(react["played"])],
            "loudness change on a surge, dB (8 s after vs 4 s before): net vs played": [S(surge_net), S(surge_played)]}
        o = rep["overall"]
        o["verdict"] = {
            "mostly stays in the song": (o["in-song share of moves (target: most)"] or 0) >= 0.6,
            # 2026-12-10 user: songs may change as often as they end - only changes that cut a song short count against it
            "song changes only when a song is due/over (<= 10% cut short)": o["song changes cutting a song short"][1] <= 0.1,
            "seams at least as natural as what played": (S(all_net) or -9) >= (S(all_played) or 9) - 0.25,
            "follows the game at least as well as what played": (S(react["net"]) or -1) >= (S(react["played"]) or 1) - 0.05,
            "rises on surges": (S(surge_net) or -9) > 0.5}
        del sn
    json.dump(rep, open(CHECK, "w", encoding="utf-8"), indent=1)
    return rep


if __name__ == "__main__":
    r = check(sys.argv[1] if len(sys.argv) > 1 else None)
    print(json.dumps(r["overall"], indent=1))
