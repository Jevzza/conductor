"""MERT as a teacher (2026-12-08). Never shipped.

MERT (m-a-p/MERT-v1-95M, pretrained on ~160k hours of music) describes what audio sounds like - groove, instruments,
mood, intensity, section - far richer than the judge's six loudness/band numbers. It is used only while training:

  embed    every rated trainer clip -> MERT layers pooled per 0.4 s tick (GPU)     -> cache/nn/mert_clips.pt
  test     JudgeNet cross-validated with vs without MERT hearing, same folds         -> cache/nn/mert_check.json

If it helps, a small student of our own learns to predict MERT's description from the stem spectrograms the GPU
renderer makes, so self-play keeps its speed and the shipped judge needs no MERT.

  python -m conductor.nn.mert embed | test          (needs: pip install "transformers>=5.25.0"; not part of the release)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

from .seam import HERE
from .decisions import DATA, TMAX, TICK, VAL

MODEL_ID = "m-a-p/MERT-v1-95M"
REV = "12af15fef9d0ac838c3f475bfbbf26d2060dd4f5"      # pinned: the code revision that was checked
SR = 24000
LAYERS = (3, 6, 9, 12)
CLIPS = os.path.join(HERE, "cache", "nn", "mert_clips.pt")


def load():
    import torch
    from transformers import AutoModel
    return AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True, revision=REV).cuda().eval().half()


def _clips():
    """Clip paths in decisions.pt order (same walk as decisions.build)."""
    ans = json.load(open(os.path.join(HERE, "review", "ab", "answers.json"), encoding="utf-8"))
    out = []
    for n, a in enumerate(ans):
        if a.get("kind") != "moment":
            continue
        mo = a["moment"]
        sp = os.path.join(HERE, "review", mo.get("strip") or "")
        if not os.path.exists(sp):
            continue
        strip = json.load(open(sp, encoding="utf-8"))
        if min(TMAX, len(strip.get("t") or [])) < 10:
            continue
        for k, clip in enumerate(mo.get("clips") or []):
            if (a.get("verdict") or {}).get(str(k)) not in VAL:
                continue
            cp = os.path.join(HERE, "review", clip)
            if os.path.exists(cp) and os.path.exists(cp[:-4] + ".json"):
                out.append(cp)
    return out


def _audio(path, n):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True).stdout
    y = np.frombuffer(raw, np.float32)[:n]
    return np.pad(y, (0, n - len(y))), len(y)


def embed_audio(model, wav, lens):
    """wav (B, N) GPU float -> (len(LAYERS), B, TMAX, 768) fp16, mean-pooled per 0.4 s tick (silence ticks zero)."""
    import torch
    x = wav - wav.mean(1, keepdim=True)
    x = x / (x.std(1, keepdim=True) + 1e-7)                   # the feature extractor's normalisation
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        hs = model(x.half(), output_hidden_states=True).hidden_states
    H = torch.stack([hs[l] for l in LAYERS]).float()          # (L, B, frames, 768), 75 frames/s
    per = int(round(75 * TICK))
    n = min(TMAX, H.shape[2] // per)
    P = torch.zeros(H.shape[0], H.shape[1], TMAX, H.shape[-1], device="cuda")
    P[:, :, :n] = H[:, :, :n * per].reshape(H.shape[0], H.shape[1], n, per, -1).mean(3)
    live = (torch.arange(TMAX, device="cuda")[None] * TICK * SR < torch.as_tensor(lens, device="cuda")[:, None]).float()
    return (P * live[None, :, :, None]).half()


def embed(batch: int = 8) -> dict:
    import torch
    from concurrent.futures import ThreadPoolExecutor
    D = torch.load(DATA, weights_only=False)
    clips = _clips()
    assert len(clips) == len(D["y"]), (len(clips), len(D["y"]))
    model = load()
    N = int(TMAX * TICK * SR)
    out = []
    with ThreadPoolExecutor(4) as ex:                          # decode the next batch while the GPU runs this one
        futs = [ex.submit(lambda b: [_audio(p, N) for p in clips[b:b + batch]], b) for b in range(0, len(clips), batch)]
        for k, f in enumerate(futs):
            ys = f.result()
            wav = torch.tensor(np.stack([y for y, _ in ys])).cuda()
            out.append(embed_audio(model, wav, [l for _, l in ys]).cpu())
            if k % 10 == 0:
                print(f"{k * batch}/{len(clips)}", flush=True)
    del model
    from .gpu import release
    release()                                                  # MERT off the GPU as soon as it is done
    E = torch.cat(out, 1)                                      # (L, n, TMAX, 768)
    torch.save({"emb": E, "layers": LAYERS}, CLIPS)
    return {"clips": len(clips), "shape": list(E.shape)}


def test(dims: int = 24) -> dict:
    """JudgeNet CV: current inputs vs + MERT (each layer, PCA to `dims` on the GPU; PCA is unsupervised)."""
    import torch
    from .decisions import cv
    D = torch.load(DATA, weights_only=False)
    E = torch.load(CLIPS, weights_only=False)["emb"]
    m = D["mask"]
    rep = {}
    keep = ("Good vs Bad AUC", "within-moment pairs ranked like you", "its #1 pick is one you rated Good/Close")
    r = cv(D=D, save=False)
    tag_keys = ("wrong song", "wrong energy", "right energy", "wrong part of the song", "wrong moment", "great song for this", "clunky transition")
    summ = lambda r: dict({k: r["JudgeNet (5-fold, unseen moments)"][k] for k in keep},
                          tags={k: r["tag AUCs (JudgeNet)"].get(k) for k in tag_keys})
    rep["current (6 sound numbers)"] = summ(r)
    for li, l in enumerate(LAYERS):
        X = E[li].float().cuda()                                # (n, TMAX, 768)
        mk = m.cuda()
        Z = X[mk]
        mu = Z.mean(0)
        U, S, V = torch.pca_lowrank(Z - mu, q=dims, center=False)
        P = ((X - mu) @ V[:, :dims]) * mk[..., None]
        P = P / (P[mk].std(0) + 1e-6)
        D2 = dict(D, x=torch.cat([D["x"], P.cpu()], -1))
        r = cv(D=D2, save=False)
        rep[f"+ MERT layer {l}"] = summ(r)
        print(json.dumps({f"layer {l}": rep[f"+ MERT layer {l}"]}), flush=True)
    json.dump(rep, open(os.path.join(HERE, "cache", "nn", "mert_check.json"), "w", encoding="utf-8"), indent=1)
    return rep


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "test"
    from .gpu import job
    with job(f"mert {cmd}", need_mb=6000):
        print(json.dumps({"embed": embed, "test": test}[cmd](), indent=1))
