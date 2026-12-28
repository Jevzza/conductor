"""The better song splitter (2026-12-28): BS-RoFormer SW, used for the drums and the drums + bass of every song.

    python -m conductor.splitter <music folder>      split the folder's songs again that still have the older split

Song processing splits a song with Demucs first (beats, sections and the short clips are made from that split) and then
calls better() here. The new split takes the old one's place unless
  - its drums + bass come out thin: it puts deep synths with the melody, which leaves some songs hollow when the melody is
    turned down, so those keep the older split;
  - there is no graphics card, or it has no room or is too slow: the older split stays, and the song can be done later.
cache/stems/<key>_split.json says which split a song has. The model (about 700 MB) is downloaded the first time.

The network below is the inference half of BS-RoFormer (Lu et al. 2023), with the layer names its published weights use.
After https://github.com/lucidrains/BS-RoFormer and https://github.com/openmirlab/bs-roformer-infer, both MIT:
Copyright (c) 2023 Phil Wang, Copyright (c) 2025 OpenMIRLab. Weights: https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEMS = os.path.join(HERE, "cache", "stems")
SR = 44100
REPO, FILE, REV = "enerjazzer/BS-ROFO-SW-Fixed", "BS-Rofo-SW-Fixed.ckpt", "a443a2985534b3bc815ef54a5d446c6a0390f974"
PARTS = ("bass", "drums", "other", "vocals", "guitar", "piano")     # the order of the weights' outputs
WANT = ("drums", "bass")                                            # the only two that are loaded and worked out
CHUNK = 588800                      # samples at a time (13 s, what it was trained for); every moment is heard twice
NEED_MB = 2000                      # free graphics memory it wants (it uses about 1.5 GB)
SLOWEST = 1.0                       # seconds of work per second of song: slower than this and the older split stays
THIN_DB, THIN_SHARE = 10.0, 0.10    # drums + bass this much weaker for this share of the song = thin
BANDS = (2,) * 24 + (4,) * 12 + (12,) * 8 + (24,) * 8 + (48,) * 8 + (128, 129)
DIM, DEPTH, HEADS, DIM_HEAD, N_FFT, HOP = 256, 12, 8, 64, 2048, 512


class NoSplitter(RuntimeError):
    """It can't run here now (no card, no room, too slow, no download): the older split stays."""


# ── the network ────────────────────────────────────────────────────────────────
def _net():
    import torch
    import torch.nn.functional as F
    from rotary_embedding_torch import RotaryEmbedding
    from torch import nn

    class Norm(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.scale, self.gamma = d ** 0.5, nn.Parameter(torch.ones(d))

        def forward(self, x):
            return F.normalize(x, dim=-1) * self.scale * self.gamma

    class Feed(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(Norm(DIM), nn.Linear(DIM, DIM * 4), nn.GELU(), nn.Identity(), nn.Linear(DIM * 4, DIM))

        def forward(self, x):
            return self.net(x)

    class Attention(nn.Module):
        def __init__(self, rot):
            super().__init__()
            inner = HEADS * DIM_HEAD
            self.rotary_embed, self.norm = rot, Norm(DIM)
            self.to_qkv, self.to_gates = nn.Linear(DIM, inner * 3, bias=False), nn.Linear(DIM, HEADS)
            self.to_out = nn.Sequential(nn.Linear(inner, DIM, bias=False))

        def forward(self, x):
            x = self.norm(x)
            b, n, _ = x.shape
            q, k, v = self.to_qkv(x).view(b, n, 3, HEADS, DIM_HEAD).permute(2, 0, 3, 1, 4)
            q, k = self.rotary_embed.rotate_queries_or_keys(q), self.rotary_embed.rotate_queries_or_keys(k)
            y = F.scaled_dot_product_attention(q, k, v)
            y = y * self.to_gates(x).permute(0, 2, 1)[..., None].sigmoid()
            return self.to_out(y.permute(0, 2, 1, 3).reshape(b, n, -1))

    class Block(nn.Module):
        def __init__(self, rot):
            super().__init__()
            self.layers = nn.ModuleList([nn.ModuleList([Attention(rot), Feed()])])

        def forward(self, x):
            for a, f in self.layers:
                x = x + a(x)
                x = x + f(x)
            return x

    class Bands(nn.Module):
        def __init__(self, dims):
            super().__init__()
            self.dims = dims
            self.to_features = nn.ModuleList([nn.Sequential(Norm(d), nn.Linear(d, DIM)) for d in dims])

        def forward(self, x):
            return torch.stack([f(p) for p, f in zip(x.split(self.dims, -1), self.to_features)], -2)

    class Mask(nn.Module):
        def __init__(self, dims):
            super().__init__()
            self.to_freqs = nn.ModuleList([nn.Sequential(nn.Sequential(nn.Linear(DIM, DIM * 4), nn.Tanh(), nn.Linear(DIM * 4, d * 2)),
                                                         nn.GLU(-1)) for d in dims])

        def forward(self, x):
            return torch.cat([f(p) for p, f in zip(x.unbind(-2), self.to_freqs)], -1)

    class Splitter(nn.Module):
        """(2, samples) -> (len(WANT), 2, samples)"""

        def __init__(self):
            super().__init__()
            dims = tuple(4 * f for f in BANDS)                      # 2 channels x real, imaginary
            t, f = RotaryEmbedding(dim=DIM_HEAD), RotaryEmbedding(dim=DIM_HEAD)
            self.layers = nn.ModuleList([nn.ModuleList([Block(t), Block(f)]) for _ in range(DEPTH)])
            self.final_norm, self.band_split = Norm(DIM), Bands(dims)
            self.mask_estimators = nn.ModuleList([Mask(dims) for _ in WANT])

        def forward(self, y):
            win = torch.hann_window(N_FFT, device=y.device)
            z = torch.stft(y.float(), N_FFT, HOP, N_FFT, win, return_complex=True)                     # (2, freq, time)
            x = torch.view_as_real(z).permute(2, 1, 0, 3).reshape(z.shape[2], -1)                      # (time, freq x 2 x 2)
            x = self.band_split(x)                                                                     # (time, band, DIM)
            for over_time, over_freq in self.layers:
                x = over_freq(over_time(x.transpose(0, 1)).transpose(0, 1))
            x = self.final_norm(x)
            out = []
            for m in self.mask_estimators:
                g = m(x).float().reshape(z.shape[2], -1, 2, 2).permute(2, 1, 0, 3).contiguous()        # (2, freq, time, re im)
                out.append(torch.istft(z * torch.view_as_complex(g), N_FFT, HOP, N_FFT, win, length=y.shape[-1]))
            return torch.stack(out)

    return Splitter()


def _weights() -> str:
    from huggingface_hub import hf_hub_download
    kw = {} if os.environ.get("HF_HOME") else {"cache_dir": os.path.join(HERE, "cache", "hf")}
    try:
        return hf_hub_download(REPO, FILE, revision=REV, local_files_only=True, **kw)
    except Exception:
        print("Downloading the better song splitter (700 MB, once)", flush=True)
        return hf_hub_download(REPO, FILE, revision=REV, **kw)


class Splitter:
    """Load once, split many. Every failure is a NoSplitter: the caller keeps the older split."""

    def __init__(self):
        import torch
        if not torch.cuda.is_available():
            raise NoSplitter("no graphics card it can use")
        self.room()
        try:
            sd = torch.load(_weights(), map_location="cpu", weights_only=True)
            sd = sd.get("state_dict", sd.get("state", sd))
            keep = {}
            for k, v in sd.items():
                if k.startswith("mask_estimators."):
                    _, i, rest = k.split(".", 2)
                    if PARTS[int(i)] not in WANT:
                        continue
                    k = f"mask_estimators.{WANT.index(PARTS[int(i)])}.{rest}"
                keep[k] = v
            net = _net()
            net.load_state_dict(keep, strict=True)
            self.net = net.eval().cuda()
        except Exception as e:
            raise NoSplitter(f"couldn't load it: {e!r}"[:200]) from e

    @staticmethod
    def room() -> None:
        import torch
        free = torch.cuda.mem_get_info()[0] / 2 ** 20
        if free < NEED_MB:
            raise NoSplitter(f"not enough free graphics memory ({free:.0f} of {NEED_MB} MB)")

    def split(self, y: np.ndarray) -> np.ndarray:
        """(2, n) at 44.1 kHz -> (drums, bass) as (2, 2, n)."""
        import torch
        n, half = y.shape[1], CHUNK // 2
        x = np.pad(y, ((0, 0), (half, half + CHUNK)))
        win = torch.hann_window(CHUNK) + 1e-4
        acc, ws = torch.zeros(2, 2, x.shape[1]), torch.zeros(x.shape[1])
        starts, t0 = range(0, x.shape[1] - CHUNK + 1, half), time.time()
        try:
            for i, a in enumerate(starts):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    o = self.net(torch.from_numpy(x[:, a:a + CHUNK]).cuda()).float().cpu()
                acc[..., a:a + CHUNK] += o * win
                ws[a:a + CHUNK] += win
                if i == 4 and (time.time() - t0) / 5 * len(starts) > SLOWEST * max(60.0, n / SR):
                    raise NoSplitter("too slow on this graphics card")
        except torch.cuda.OutOfMemoryError as e:
            raise NoSplitter("ran out of graphics memory") from e
        out = (acc / ws.clamp(min=1e-3))[..., half:half + n].numpy()
        if not np.isfinite(out).all():
            raise NoSplitter("the result was broken")
        return out

    def close(self) -> None:
        import torch
        self.net = None
        torch.cuda.empty_cache()


# ── one song ───────────────────────────────────────────────────────────────────
def mark_path(key: str) -> str:
    return os.path.join(STEMS, key + "_split.json")


def settled(key: str) -> bool:
    """Has this song had its go with the better splitter (it uses it, or came out thin)?"""
    try:
        with open(mark_path(key), encoding="utf-8") as f:
            return json.load(f).get("split") in ("better", "thin")
    except (OSError, ValueError):
        return False


def mark(key: str, split: str) -> None:
    tmp = mark_path(key) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"split": split}, f)
    os.replace(tmp, mark_path(key))


def _level(x: np.ndarray) -> np.ndarray:
    """dB of every second of (n, 2)."""
    m = len(x) // SR * SR
    return 20 * np.log10(np.sqrt((x[:m].reshape(-1, SR * x.shape[1]) ** 2).mean(1)) + 1e-6)


def thin(old: np.ndarray, new: np.ndarray) -> bool:
    """Did drums + bass that were clearly there (old) mostly go missing in the new split? Both (n, 2)."""
    o, w = _level(old), _level(new)
    m = min(len(o), len(w))
    if not m:
        return False
    o, w = o[:m], w[:m]
    there = o > max(-35.0, np.percentile(o, 90) - 15)
    return bool((there & (w < o - THIN_DB)).mean() > THIN_SHARE)


def _write(path: str, audio: np.ndarray) -> None:
    import soundfile as sf
    sf.write(path + ".new", audio, SR, subtype="PCM_16", format="FLAC")


def _put(path: str) -> None:
    from .nn.song_prep import replace                       # waits while the playing app reads the file
    replace(path + ".new", path)


def better(sp: Splitter, key: str, path: str, old_rhythm: np.ndarray, then=None) -> bool:
    """Split the song again and put the result in place of the older split, then `then(key)`; marked as done last, so a
    stopped run does the song again. -> False: thin, the older one stays."""
    import librosa
    y, _ = librosa.load(path, sr=SR, mono=False)
    y = np.atleast_2d(y).astype(np.float32)
    y = np.vstack([y, y]) if y.shape[0] == 1 else y[:2]
    if abs(y.shape[1] - len(old_rhythm)) > 1:
        raise ValueError("the song file isn't the one it was split from")
    drums, bass = sp.split(y)
    drums, rhythm = drums.T, (drums + bass).T
    if thin(old_rhythm, rhythm):
        mark(key, "thin")
        return False
    out = [os.path.join(STEMS, key + "_rhythm.flac"), os.path.join(STEMS, key + "_drums.flac")]
    for p, a in zip(out, (rhythm, drums)):
        _write(p, a)
    for p in out:
        _put(p)
    if then:
        then(key)
    mark(key, "better")
    return True


# ── songs processed before ─────────────────────────────────────────────────────
def pending(folders) -> list[tuple[str, str]]:
    """(key, path) of the processed songs that haven't had their go yet, in the folders' order."""
    from .analysis import cache_key
    from .library import scan
    out, seen = [], set()
    for f in folders:
        if not os.path.isdir(f):
            continue
        for p in scan(f):
            k = cache_key(p)
            if k in seen:
                continue
            seen.add(k)
            if not settled(k) and all(os.path.exists(os.path.join(STEMS, k + e))
                                      for e in ("_rhythm.flac", "_drums.flac", "_callouts.json")):
                out.append((k, p))
    return out


def redo(folders) -> dict:
    """Split every pending song again, and make what the net hears of it from the new split. One song is finished before
    the next starts, so it can be stopped at any time."""
    import soundfile as sf
    from .nn import song_prep
    from .train_libs import _low_priority
    jobs = pending(folders)
    res = {"better": 0, "thin": 0, "failed": 0, "left": len(jobs), "why": ""}
    if not jobs:
        return res
    _low_priority()
    try:
        sp = Splitter()
    except NoSplitter as e:
        return dict(res, why=str(e))
    bad = 0
    try:
        for i, (key, path) in enumerate(jobs, 1):
            t0, title = time.time(), os.path.splitext(os.path.basename(path))[0][:60]
            try:
                old, _ = sf.read(os.path.join(STEMS, key + "_rhythm.flac"), dtype="float32", always_2d=True)
                ok = better(sp, key, path, old, song_prep.renew)
                res["better" if ok else "thin"] += 1
                res["left"] -= 1
                bad = 0
                print(f"[{i}/{len(jobs)}] {time.time() - t0:4.1f}s {title}{'' if ok else ' (kept the older split)'}", flush=True)
            except NoSplitter as e:
                res["why"] = str(e)
                break
            except Exception as e:
                res["failed"] += 1
                bad += 1
                print(f"[{i}/{len(jobs)}] FAIL {title}: {e!r}"[:200], flush=True)
                if bad >= 5:
                    res["why"] = "five songs in a row failed"
                    break
    finally:
        sp.close()
    return res


if __name__ == "__main__":
    for s_ in (sys.stdout, sys.stderr):
        s_.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    print("DONE " + json.dumps(redo(sys.argv[1:])), flush=True)
