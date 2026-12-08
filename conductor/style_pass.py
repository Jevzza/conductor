"""Song style fingerprint (2026-12-05, user: blending two songs of different genres at high intensity is
too hard; de-incentivise it unless it's a drop / cut). Discogs-EffNet (MTG, ONNX, CPU): 400 Discogs style
scores + a 1280-number embedding, averaged over the song and over each section.

  cache/style/<key>.npz   emb (1280,), act (400,), seg_emb (n_segments, 1280)
  analysis json  d["style"] = {"top": [[label, score], ...5], "genre": parent genre of the top style}

    python -m conductor.style_pass <folder> [<folder> ...]

Model: Alonso-Jimenez, Serra, Bogdanov (ISMIR 2022), essentia.upf.edu/models, CC BY-NC-SA 4.0.
"""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(HERE, "cache")
STYLE_DIR = os.path.join(CACHE, "style")
MODEL = os.path.join(HERE, "models", "style", "discogs-effnet-bsdynamic-1.onnx")
LABELS = os.path.join(HERE, "models", "style", "discogs-effnet-bsdynamic-1.json")
SR, NFFT, HOP, PATCH, PHOP = 16000, 512, 256, 128, 62      # essentia TensorflowInputMusiCNN / EffNet patching
FPS = SR / HOP

_sess = None


def labels() -> list[str]:
    return json.load(open(LABELS, encoding="utf-8"))["classes"]


def _session():
    global _sess
    if _sess is None:
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = 2
        _sess = ort.InferenceSession(MODEL, o, providers=["CPUExecutionProvider"])
    return _sess


def mel(y: np.ndarray) -> np.ndarray:
    """(frames, 96) log mel, matching essentia's TensorflowInputMusiCNN."""
    import librosa
    m = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=NFFT, hop_length=HOP, n_mels=96, fmin=0, fmax=8000,
                                       htk=False, norm="slaney", power=2.0, center=False, window="hann")
    return np.log10(1 + 10000 * m).T.astype(np.float32)


def infer(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-patch activations (n,400), embeddings (n,1280), patch centre times (n,)."""
    M = mel(y)
    if len(M) < PATCH:
        M = np.pad(M, ((0, PATCH - len(M)), (0, 0)))
    starts = list(range(0, len(M) - PATCH + 1, PHOP))
    X = np.stack([M[s:s + PATCH] for s in starts])
    s = _session()
    acts, embs = [], []
    for k in range(0, len(X), 64):
        a, e = s.run(None, {s.get_inputs()[0].name: X[k:k + 64]})
        acts.append(a)
        embs.append(e)
    return np.concatenate(acts), np.concatenate(embs), (np.asarray(starts) + PATCH / 2) / FPS


def style_path(path: str) -> str:
    from .analysis import cache_key
    return os.path.join(STYLE_DIR, cache_key(path) + ".npz")


def load_style(path: str):
    p = style_path(path)
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return {k: z[k] for k in z.files}


def work(path: str) -> str:
    import librosa
    from .analysis import cache_key
    try:
        c = os.path.join(CACHE, cache_key(path) + ".json")
        out = style_path(path)
        if os.path.exists(out) or not os.path.exists(c):
            return "skip"
        with open(c, encoding="utf-8") as f:
            d = json.load(f)
        y, _ = librosa.load(path, sr=SR, mono=True)
        act, emb, tc = infer(y)
        seg = []
        for sd in d["segments"]:
            m = (tc >= sd["start"]) & (tc < sd["end"])
            if not m.any():
                m = np.abs(tc - (sd["start"] + sd["end"]) / 2) == np.abs(tc - (sd["start"] + sd["end"]) / 2).min()
            seg.append(emb[m].mean(0))
        A, E = act.mean(0), emb.mean(0)
        os.makedirs(STYLE_DIR, exist_ok=True)
        np.savez_compressed(out, emb=E.astype(np.float32), act=A.astype(np.float32),
                            seg_emb=np.asarray(seg, np.float32))
        L = labels()
        top = [[L[i], round(float(A[i]), 3)] for i in np.argsort(-A)[:5]]
        d["style"] = {"top": top, "genre": top[0][0].split("---")[0]}
        with open(c, "w", encoding="utf-8") as f:
            json.dump(d, f)
        return "ok"
    except Exception as e:
        return f"FAIL {os.path.basename(path)}: {e!r}"


_emb: dict = {}


def _unit(path: str):
    if path not in _emb:
        try:
            s = load_style(path)
        except Exception:
            s = None
        _emb[path] = None if s is None else s["emb"] / (np.linalg.norm(s["emb"]) + 1e-9)
    return _emb[path]


def distance(a: str, b: str) -> float | None:
    """0 = same style, higher = further apart (cosine distance of the song embeddings). None = not processed."""
    if a == b:
        return 0.0
    x, y = _unit(a), _unit(b)
    if x is None or y is None:
        return None
    return float(1 - x @ y)


# 2026-12-05: "wrong song, too calm" sets (Atoma Prime, Forgotten Battlefield) lean ambient/orchestral with little beat.
CALM_STYLES = ("Ambient", "Drone", "Dark Ambient", "New Age", "Modern Classical", "Score", "Soundtrack", "Neo-Classical",
               "Romantic", "Classical", "Choral", "Folk", "Celtic", "Medieval", "Ethereal")
BEAT_STYLES = ("Techno", "Industrial", "EBM", "Drum n Bass", "Jungle", "Breakbeat", "Breaks", "Electro", "Dubstep",
               "Hardcore", "Hardstyle", "Hard Techno", "Big Beat", "Darkwave", "Synthwave", "Electro House", "Trance",
               "Heavy Metal", "Thrash", "Industrial Metal", "Nu Metal", "Alternative Metal", "Death Metal", "Black Metal",
               "Metalcore", "Hard Rock", "Rhythmic Noise", "Glitch", "Halftime", "Drumstep", "Neurofunk", "Hip Hop", "Trap",
               "EDM", "Bass Music", "Hard Trance", "Gabber")
_idx: dict = {}


def calm_lean(path: str) -> bool | None:
    """True when the song's styles are mostly calm/orchestral rather than beat-driven (None = not processed).
    Too blunt for the live director (flags Darktide Main Theme); used to pick intense Video Games songs."""
    s = load_style(path)
    if s is None:
        return None
    if not _idx:
        L = [l.split("---")[1] for l in labels()]
        _idx["c"] = [i for i, l in enumerate(L) if l in CALM_STYLES]
        _idx["b"] = [i for i, l in enumerate(L) if l in BEAT_STYLES]
    a = s["act"]
    return bool(a[_idx["c"]].sum() > 1.5 * a[_idx["b"]].sum())


def main(folders: list[str], procs: int = 6) -> None:
    from .library import scan
    files = [p for fo in folders for p in scan(fo)]
    with get_context("spawn").Pool(procs) as pool:
        res = []
        for i, r in enumerate(pool.imap_unordered(work, files), 1):
            res.append(r)
            if i % 25 == 0 or i == len(files):
                print(f"style {i}/{len(files)}", flush=True)
    print(sum(r == "ok" for r in res), "new;", [r for r in res if r.startswith("FAIL")][:5])


if __name__ == "__main__":
    main(sys.argv[1:])
