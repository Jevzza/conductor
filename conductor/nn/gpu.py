"""GPU lifecycle (2026-12-08). User: models on the GPU are "spun up and spun down appropriately ... when we're idling
and we're not training, we close stuff down".

Rules this enforces:
  - GPU work runs in one-off processes (training, rendering, scoring) that exit when done - nothing resident.
  - Inside a job, each phase frees what it loaded before the next starts (`release`), e.g. MERT is unloaded
    before the judge trains.
  - `job()` wraps a whole command: checks free VRAM first, frees everything on exit (also on errors), and reports
    the peak it used.
"""
from __future__ import annotations

import contextlib
import gc
import subprocess
import sys
import time

_CACHES: list = []          # (owner module, attribute name) of module-level GPU caches to clear on release


def register(module, attr: str) -> None:
    _CACHES.append((module, attr))


def free_mb() -> int | None:
    """Free VRAM on the card as the driver sees it (all processes)."""
    for _ in range(3):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=20).stdout
            return int(out.split()[0])
        except Exception:
            pass
    try:                                     # 2026-12-09: nvidia-smi can stall under load - ask the driver via torch
        import torch
        return int(torch.cuda.mem_get_info()[0] // 2 ** 20)
    except Exception:
        return None


def release(*objs) -> None:
    """Drop GPU caches and the given objects' references, then hand the memory back to the driver."""
    import torch
    for mod, attr in _CACHES:
        v = getattr(mod, attr, None)
        if isinstance(v, (dict, list)):
            v.clear()
        elif v is not None:
            setattr(mod, attr, None)
    del objs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


@contextlib.contextmanager
def job(name: str, need_mb: int = 2000):
    import torch
    f = free_mb()
    if f is not None and f < need_mb:
        print(f"[gpu] {name}: only {f} MB VRAM free (wants {need_mb}); running with smaller batches", file=sys.stderr, flush=True)
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    try:
        yield
    finally:
        peak = torch.cuda.max_memory_allocated() / 2**20
        release()
        print(f"[gpu] {name}: done in {time.time() - t0:.0f}s, peak {peak:.0f} MB, released", file=sys.stderr, flush=True)
