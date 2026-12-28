"""SeamNet - a GPU network that hears whether a transition is seamless (2026-12-07).

The user's #1 complaint is clunky transitions. Ratings are few, but real music is plentiful: every bar line in 866
stem-split songs is a perfectly seamless "transition". SeamNet is trained to tell a real ~6 s window of a song from a
synthetic join built out of the same material:

  positive   a real window around a downbeat (30% of them on a section boundary - big changes can be natural too)
  cut        song A up to a downbeat, song B from a downbeat (tempo-matched)
  same       the same song jumping to a far-away bar
  offgrid    a cut where B comes in off the beat
  xfade      an equal-power crossfade of 1-4 bars (what the blender does)
  stemswap   at the bar line, some stems continue from A and the rest switch to B (the layered blends)

Joins are built in the mel-power domain on the GPU from per-stem spectrograms (drums / bass / everything else), so
millions of distinct examples cost nothing. The output, p(natural), scores ANY rendered audio - it is checked against
your own "clunky transition" vs "seamless / feels natural" tags on the rated clips (the hand-made clunk score: 0.55).

  python -m conductor.nn.seam prep            spectrograms for every stem-split song -> cache/nn/mel (waits for the game)
  python -m conductor.nn.seam train [steps]   train on the GPU -> models/seamnet.pt
  python -m conductor.nn.seam eval            AUC against your clip tags -> cache/nn/seam_eval.json
"""
from __future__ import annotations

import glob
import json
import math
import os
import random
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.path.join(HERE, "cache")
OUT = os.path.join(CACHE, "nn")
MEL_DIR = os.path.join(OUT, "mel")
MODEL = os.path.join(HERE, "models", "seamnet.pt")

SR, N_FFT, HOP, N_MELS = 22050, 2048, 512, 80
W, J = 256, 128                     # window frames (~5.9 s) and where the join sits in it
STEMS = ("drums", "bass", "top")
TYPES = ("natural", "cut", "same", "offgrid", "xfade", "stemswap")


def _decode(path: str) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def _melspec(device=None):
    """device None: the live device (gpu.device(): the graphics card when there is one)."""
    import torchaudio
    if device is None:
        from .gpu import device as _d
        device = _d()
    return torchaudio.transforms.MelSpectrogram(sample_rate=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS,
                                                power=1.0).to(device)          # magnitude; power = square


# ── prep ─────────────────────────────────────────────────────────────────────
def song_mel(key: str, mel):
    """One stem-split song's (3, 80, T) fp16 magnitudes and its json (title, bar grid). ValueError: not usable."""
    import torch
    from .. import pathmap
    d = json.load(open(os.path.join(CACHE, key + ".json"), encoding="utf-8"))
    song = pathmap.local(d["path"])
    if len(d.get("downbeats") or []) < 16 or not os.path.exists(song):
        raise ValueError("no steady beat" if os.path.exists(song) else "the song file is gone")
    mix = _decode(song)
    dr = _decode(os.path.join(CACHE, "stems", key + "_drums.flac"))
    rh = _decode(os.path.join(CACHE, "stems", key + "_rhythm.flac"))
    L = min(len(mix), len(dr), len(rh))
    if L < SR * 30:
        raise ValueError("under 30 s of song or stems")
    if L < 0.95 * len(mix):
        raise ValueError("its stems are shorter than the song (a split that was cut off): process it again")
    parts = np.stack([dr[:L], rh[:L] - dr[:L], mix[:L] - rh[:L]])                # drums, bass, top
    with torch.no_grad():
        m = mel(torch.from_numpy(parts).to(next(mel.buffers()).device)).half().cpu().numpy()              # (3, 80, T)
    fr = lambda ts: [int(round(t * SR / HOP)) for t in ts]
    # "added": made by song processing - its title never takes over one the library already had (gpu_render.key_for)
    return m, {"key": key, "title": d.get("title"), "tempo": d.get("tempo"), "key_name": d.get("key"),
               "mode": d.get("mode"), "frames": int(m.shape[-1]), "downbeats": fr(d["downbeats"]),
               "beats": fr(d.get("beats") or []),
               "sections": fr([s["start"] for s in d.get("segments") or [] if s.get("start", 0) > 0]), "added": 1}


def save_mel(key: str, m, info: dict) -> None:
    """Each file in one step, the json last: a song is there once its json is."""
    out = os.path.join(MEL_DIR, key)
    with open(out + ".npy.tmp", "wb") as fh:
        np.save(fh, m)
    os.replace(out + ".npy.tmp", out + ".npy")
    with open(out + ".json.tmp", "w", encoding="utf-8") as fh:
        json.dump(info, fh)
    os.replace(out + ".json.tmp", out + ".json")


def prep() -> None:
    """Per-stem magnitude mels (fp16) + bar grid for every song that has stems. Resumable."""
    from ..train_libs import _game_running, _low_priority
    _low_priority()
    while _game_running():
        print("waiting for Darktide to close", flush=True)
        time.sleep(120)
    os.makedirs(MEL_DIR, exist_ok=True)
    mel = _melspec()
    keys = sorted(os.path.basename(p)[:-len("_drums.flac")] for p in glob.glob(os.path.join(CACHE, "stems", "*_drums.flac")))
    done = 0
    for n, key in enumerate(keys):
        if all(os.path.exists(os.path.join(MEL_DIR, key + e)) for e in (".npy", ".json")):
            done += 1
            continue
        try:
            t0 = time.time()
            m, info = song_mel(key, mel)
            save_mel(key, m, info)
            done += 1
            print(f"[{n + 1}/{len(keys)}] {time.time() - t0:4.1f}s {(info['title'] or key)[:50]}", flush=True)
        except ValueError:
            continue
        except Exception as e:
            print(f"[{n + 1}/{len(keys)}] skip {key}: {e}", flush=True)
    print(f"prep done: {done} songs", flush=True)


# ── data: synthetic joins on the GPU ─────────────────────────────────────────
class Bank:
    """Every song's stem mels in one GPU tensor; builds batches of real windows and synthetic joins."""

    def __init__(self, keys, device="cuda"):
        import torch
        self.dev = device
        mats, self.songs, off = [], [], 0
        for k in keys:
            meta = json.load(open(os.path.join(MEL_DIR, k + ".json"), encoding="utf-8"))
            m = np.load(os.path.join(MEL_DIR, k + ".npy"))
            T = m.shape[-1]
            db = [f for f in meta["downbeats"] if J + 32 <= f <= T - (W - J) - 8 - 32]
            if len(db) < 8 or not meta.get("tempo"):
                continue
            secs = [f for f in meta["sections"] if J + 32 <= f <= T - (W - J) - 8]
            beat = 60.0 / float(meta["tempo"]) * SR / HOP                         # frames per beat
            self.songs.append({"key": k, "off": off, "T": T, "db": db, "secs": secs, "tempo": float(meta["tempo"]),
                               "beat": beat})
            mats.append(m)
            off += T
        self.M = torch.from_numpy(np.concatenate(mats, axis=-1)).to(device)           # (3, 80, total) fp16
        self.tempos = np.array([s["tempo"] for s in self.songs])

    def _partner(self, rng, a):
        """A different song whose tempo (or double/half) is within 12%, and the stretch rate to match A."""
        tA = self.songs[a]["tempo"]
        for _ in range(40):
            b = rng.randrange(len(self.songs))
            if b == a:
                continue
            for mult in (1.0, 2.0, 0.5):
                r = tA / (self.tempos[b] * mult)
                if 0.88 <= r <= 1.12:
                    return b, r           # B frames advanced per A frame, so B plays at A's tempo
        return None, 1.0

    def batch(self, n, rng, p_pos=0.5):
        """x: (n, 1, 80, W) normalised log-mel of the mix; y: 1 natural / 0 join; kind: index into TYPES."""
        import torch
        idxA = np.zeros((n, W), np.float32)
        idxB = np.zeros((n, W), np.float32)
        wA = np.zeros((n, 3, W), np.float32)
        wB = np.zeros((n, 3, W), np.float32)
        kind = np.zeros(n, np.int64)
        f = np.arange(W, dtype=np.float32)
        for i in range(n):
            a = rng.randrange(len(self.songs))
            A = self.songs[a]
            j = J + rng.randint(-24, 24)                       # the join is near, not exactly at, the centre
            if A["secs"] and rng.random() < 0.3:
                ja = rng.choice(A["secs"])
            else:
                ja = rng.choice(A["db"])
            idxA[i] = A["off"] + ja + (f - j)
            wA[i] = 1.0
            if rng.random() < p_pos:
                continue                                         # natural
            t = rng.choice(("cut", "cut", "same", "offgrid", "xfade", "xfade", "stemswap", "stemswap"))
            kind[i] = TYPES.index(t)
            if t == "same":
                far = [d for d in A["db"] if abs(d - ja) > 8 * 4 * A["beat"]]
                b, rate, jb = a, 1.0, rng.choice(far or A["db"])
            else:
                b, rate = self._partner(rng, a)
                if b is None:
                    b, rate = rng.randrange(len(self.songs)), 1.0
                jb = rng.choice(self.songs[b]["db"])
            B = self.songs[b]
            shift = 0.0
            if t == "offgrid":
                shift = rng.choice((0.25, 0.5, 0.75, 1.5, 2.5)) * B["beat"]
            pos = B["off"] + jb + shift + (f - j) * rate
            idxB[i] = np.clip(pos, B["off"], B["off"] + B["T"] - 2)
            post = (f >= j).astype(np.float32)
            if t in ("cut", "same", "offgrid"):
                wA[i] = 1.0 - post
                wB[i] = post
            elif t == "xfade":
                L = rng.choice((1, 2, 4)) * 4 * A["beat"]
                L = min(L, W - 16)
                start = j - L if rng.random() < 0.5 else j - L / 2
                ph = np.clip((f - start) / L, 0.0, 1.0) * (math.pi / 2)
                wA[i] = np.cos(ph) ** 2
                wB[i] = np.sin(ph) ** 2
            else:                                                # stemswap: some stems switch to B at the bar line
                sw = [k for k in range(3) if rng.random() < 0.5] or [rng.randrange(3)]
                if len(sw) == 3:
                    sw = sw[:2]
                for k in sw:
                    wA[i, k] = 1.0 - post
                    wB[i, k] = post
        T = lambda a: torch.from_numpy(a).to(self.dev)
        x = self._gather(T(idxA), T(wA)) + self._gather(T(idxB), T(wB))        # (n, 80, W) power of the mix
        gain = T(np.array([10 ** rng.uniform(-0.6, 0.6) for _ in range(n)], np.float32))[:, None, None]
        x = torch.log(x * gain + 1e-4)
        x = x - x.mean(dim=(1, 2), keepdim=True)
        y = T((kind == 0).astype(np.float32))
        return x[:, None], y, T(kind)

    def _gather(self, idx, w):
        """sum over stems of w * |mel|^2 at fractional frame positions idx (linear interp). idx (n,W), w (n,3,W)."""
        import torch
        n = idx.shape[0]
        lo = idx.floor().long().clamp(0, self.M.shape[-1] - 2)
        fr = (idx - lo.float()).clamp(0, 1)
        flat_lo, flat_hi = lo.reshape(-1), (lo + 1).reshape(-1)
        a = self.M[:, :, flat_lo].float().reshape(3, N_MELS, n, W)
        b = self.M[:, :, flat_hi].float().reshape(3, N_MELS, n, W)
        mag = a * (1 - fr)[None, None] + b * fr[None, None]                    # (3, 80, n, W)
        pw = mag.square() * w.permute(1, 0, 2)[:, None]                         # weights (3, 1, n, W)
        return pw.sum(0).permute(1, 0, 2)                                       # (n, 80, W)


# ── model ────────────────────────────────────────────────────────────────────
def build():
    import torch
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, cin, cout, stride):
            super().__init__()
            self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
            self.b1 = nn.BatchNorm2d(cout)
            self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
            self.b2 = nn.BatchNorm2d(cout)
            self.sk = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)) \
                if (cin != cout or stride != 1) else nn.Identity()

        def forward(self, x):
            h = nn.functional.gelu(self.b1(self.c1(x)))
            return nn.functional.gelu(self.b2(self.c2(h)) + self.sk(x))

    class SeamNet(nn.Module):
        def __init__(self, d=256):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(1, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.GELU())
            self.cnn = nn.Sequential(Block(32, 64, 2), Block(64, 64, 1), Block(64, 128, 2), Block(128, 128, 1),
                                     Block(128, 192, 2), Block(192, d, (2, 1)))   # freq /16, time /8
            self.pos = nn.Parameter(torch.zeros(1, W // 8, d))
            layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(layer, 3)
            self.att = nn.Linear(d, 1)
            self.head = nn.Linear(d, 1)
            self.aux = nn.Linear(d, len(TYPES))

        def forward(self, x):
            h = self.cnn(self.stem(x)).mean(2).transpose(1, 2)               # (n, W/8, d)
            h = self.tf(h + self.pos)
            a = torch.softmax(self.att(h), 1)
            z = (a * h).sum(1)
            return self.head(z).squeeze(-1), self.aux(z)

    return SeamNet()


def _split(keys):
    rng = random.Random(1234)
    ks = sorted(keys)
    rng.shuffle(ks)
    nv = max(20, len(ks) // 10)
    return ks[nv:], ks[:nv]


def train(steps: int = 30000, batch: int = 256) -> dict:
    import torch
    from sklearn.metrics import roc_auc_score
    from ..train_libs import _game_running, _low_priority
    _low_priority()
    while _game_running():
        print("waiting for Darktide to close", flush=True)
        time.sleep(120)
    keys = [os.path.basename(p)[:-4] for p in glob.glob(os.path.join(MEL_DIR, "*.npy"))]
    tr, va = _split(keys)
    t0 = time.time()
    btr, bva = Bank(tr), Bank(va)
    print(f"bank: {len(btr.songs)} train / {len(bva.songs)} held-out songs, {time.time() - t0:.0f}s", flush=True)
    vrng = random.Random(7)
    val = [bva.batch(batch, vrng) for _ in range(16)]                     # fixed held-out set
    net = build().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=steps, pct_start=0.05)
    bce = torch.nn.BCEWithLogitsLoss()
    ce = torch.nn.CrossEntropyLoss()
    rng = random.Random()
    log = open(os.path.join(OUT, "seam_train.log"), "a", encoding="utf-8", buffering=1)
    best, hist = 0.0, []
    for step in range(1, steps + 1):
        x, y, k = btr.batch(batch, rng)
        if rng.random() < 0.5:                                           # SpecAugment-style frequency mask
            f0 = rng.randrange(N_MELS - 12)
            x[:, :, f0:f0 + rng.randint(4, 12)] = 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo, ax = net(x)
            loss = bce(lo.float(), y) + 0.3 * ce(ax.float(), k)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == steps:
            net.eval()
            ps, ys, ks = [], [], []
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for vx, vy, vk in val:
                    ps.append(torch.sigmoid(net(vx)[0].float()).cpu())
                    ys.append(vy.cpu())
                    ks.append(vk.cpu())
            net.train()
            p, yy, kk = torch.cat(ps).numpy(), torch.cat(ys).numpy(), torch.cat(ks).numpy()
            auc = float(roc_auc_score(yy, p))
            per = {TYPES[t]: round(float(roc_auc_score(np.r_[np.ones((kk == 0).sum()), np.zeros((kk == t).sum())],
                                                        np.r_[p[kk == 0], p[kk == t]])), 3)
                   for t in range(1, len(TYPES)) if (kk == t).any()}
            msg = f"step {step} loss {loss.item():.3f} held-out AUC {auc:.3f} {per} {time.time() - t0:.0f}s"
            print(msg, flush=True)
            log.write(msg + "\n")
            hist.append({"step": step, "auc": auc, "per": per})
            if auc >= best:
                best = auc
                torch.save({"state": net.state_dict(), "step": step, "auc": auc, "per": per,
                            "cfg": {"SR": SR, "N_FFT": N_FFT, "HOP": HOP, "N_MELS": N_MELS, "W": W}}, MODEL)
    rep = {"best_heldout_auc": best, "history": hist, "train_songs": len(btr.songs), "heldout_songs": len(bva.songs)}
    json.dump(rep, open(os.path.join(OUT, "seam_train.json"), "w", encoding="utf-8"), indent=1)
    return rep


# ── use ──────────────────────────────────────────────────────────────────────
_NET = {}


def load(device="cuda"):
    import torch
    if "net" not in _NET:
        ck = torch.load(MODEL, map_location=device)
        net = build().to(device)
        net.load_state_dict(ck["state"])
        _NET["net"], _NET["mel"] = net.eval(), _melspec(device)
    return _NET["net"], _NET["mel"]


def score(y: np.ndarray, sr: int, times) -> list[float]:
    """p(natural) for a window centred on each time (seconds) in mono audio y. Low = sounds like a join."""
    import torch
    if y.ndim > 1:
        y = y.mean(1)
    if sr != SR:
        import librosa
        y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=SR)
    net, mel = load()
    with torch.no_grad():
        m = mel(torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)).cuda()).square()   # (80, T)
        T = m.shape[-1]
        xs = []
        for t in times:
            c = int(round(t * SR / HOP))
            idx = torch.arange(c - J, c - J + W, device=m.device).clamp(0, T - 1)
            xs.append(m[:, idx])
        if not xs:
            return []
        x = torch.log(torch.stack(xs) + 1e-4)
        x = x - x.mean(dim=(1, 2), keepdim=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return torch.sigmoid(net(x[:, None])[0].float()).cpu().tolist()


def evaluate() -> dict:
    """Does SeamNet agree with your ears? Worst seam per rated clip vs your clunky / seamless tags and verdicts."""
    from sklearn.metrics import roc_auc_score
    ans = json.load(open(os.path.join(HERE, "review", "ab", "answers.json"), encoding="utf-8"))
    recs = []
    for a in ans:
        m = a.get("moment") or {}
        for k, clip in enumerate(m.get("clips") or []):
            v = (a.get("verdict") or {}).get(str(k))
            tags = set((a.get("tags") or {}).get(str(k), []))
            if v is None and not tags:
                continue
            p = os.path.join(HERE, "review", clip)
            if not os.path.exists(p):
                continue
            y = _decode(p)
            dur = len(y) / SR
            seams = [x.get("t0") for x in ((m.get("layers") or [[]] * len(m["clips"]))[k] or []) if isinstance(x, dict)]
            seams += list(((m.get("seams") or [[]] * len(m["clips"]))[k] or [])[1:])
            seams = [float(s) for s in seams if isinstance(s, (int, float)) and 1.0 <= s <= dur - 1.0]
            grid = list(np.arange(3.0, max(3.5, dur - 3.0), 1.0))
            ps = score(y, SR, seams + grid)
            ss, gs = ps[:len(seams)], ps[len(seams):]
            recs.append({"v": v, "tags": sorted(tags), "seam_min": min(ss) if ss else None,
                         "slide_min": min(gs) if gs else None, "n_seams": len(seams)})
    out = {"clips": len(recs)}

    def auc(pos, neg, key):
        xs = [(1, r[key]) for r in recs if pos(r) and r[key] is not None] + \
             [(0, r[key]) for r in recs if neg(r) and r[key] is not None]
        if len({c for c, _ in xs}) < 2:
            return None
        # AUC > 0.5: SeamNet scores the clips YOU called smooth as more natural
        return {"auc": round(float(roc_auc_score([c for c, _ in xs], [x for _, x in xs])), 3),
                "n": f"{sum(c for c, _ in xs)} vs {sum(1 - c for c, _ in xs)}"}
    smooth = lambda r: "seamless" in r["tags"] or "feels natural" in r["tags"]
    clunky = lambda r: "clunky transition" in r["tags"]
    for key in ("seam_min", "slide_min"):
        out[f"{key}: smooth vs clunky tag"] = auc(smooth, clunky, key)
        out[f"{key}: Good vs Bad"] = auc(lambda r: r["v"] == "good", lambda r: r["v"] == "bad", key)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "seam_eval.json"), "w", encoding="utf-8"), indent=1)
    json.dump(recs, open(os.path.join(OUT, "seam_eval_recs.json"), "w", encoding="utf-8"))
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    if cmd == "prep":
        prep()
    elif cmd == "train":
        print(json.dumps(train(int(sys.argv[2]) if len(sys.argv) > 2 else 30000), indent=1))
    elif cmd == "eval":
        print(json.dumps(evaluate(), indent=1))
