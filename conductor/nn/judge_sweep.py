"""Judge sweep (2026-12-11): is the teacher under/over-fit? Same R3 bench, varying training length, ensemble size
and SURF cropping. Each variant appends a line to cache/nn/judge_bench.jsonl. Training-only.

  python -m conductor.nn.judge_sweep [names...]      default: all variants
"""
from __future__ import annotations

import functools
import json
import sys

from . import judge_bench as JB
from . import decisions as DC

VARIANTS = {
    "steps300": dict(steps=300),
    "steps1200": dict(steps=1200),
    "steps2400": dict(steps=2400),
    "crop": dict(crop=True),
    "seeds10": dict(seeds=10),
}


def run(names):
    orig = DC._fit
    out = {}
    for n in names:
        v = dict(VARIANTS[n])
        seeds = v.pop("seeds", 5)
        JB._fit = functools.partial(orig, **v) if v else orig
        r = JB.bench(f"sweep {n}", w_trans=0.5, student=True, seeds=seeds, note=json.dumps(VARIANTS[n]))
        out[n] = (r["moments: pairs ordered like you"], r["transitions test half: pairs ordered like you"])
        print(n, out[n], flush=True)
    JB._fit = orig
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from .gpu import job
    with job("judge sweep", need_mb=1500):
        print(json.dumps(run(sys.argv[1:] or list(VARIANTS)), indent=1))
