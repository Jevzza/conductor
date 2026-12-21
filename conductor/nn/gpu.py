"""GPU lifecycle (2026-12-08). User: models on the GPU are "spun up and spun down appropriately ... when we're idling
and we're not training, we close stuff down".

Rules this enforces:
  - GPU work runs in one-off processes (training, rendering, scoring) that exit when done - nothing resident.
  - Inside a job, each phase frees what it loaded before the next starts (`release`), e.g. MERT is unloaded
    before the judge trains.
  - `job()` wraps a whole command: checks free VRAM first, frees everything on exit (also on errors), and reports
    the peak it used.

The live device (2026-12-20, AMD / CPU fallback). The live net and everything it reaches (rendering its candidate
moves, the song event inputs, song processing) runs on ONE device: `device()`. It is the graphics card when PyTorch
has one (torch.cuda is the NVIDIA and the ROCm/AMD API alike), else the processor; net_director moves a session to
the processor with `use("cpu")` when the card fails. CONDUCTOR_DEVICE=cpu forces the processor (diagnostics).
Training stays on the graphics card only: its loops say "cuda" themselves, and device() never gives the processor
outside the live app (`live()`: the app, standalone mode, song processing, gpu_check) - there it raises instead.
"""
from __future__ import annotations

import contextlib
import gc
import os
import shutil
import subprocess
import sys
import time

_CACHES: list = []          # (owner module, attribute name) of module-level GPU caches to clear on release
_DEV: dict = {"dev": None, "live": False}   # the device once chosen (None: not yet); live: the processor is allowed


def register(module, attr: str) -> None:
    _CACHES.append((module, attr))


def _cuda_ok() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def live() -> None:
    """This process plays music (the app, standalone mode, song processing, gpu_check): the processor may stand in
    for the graphics card. Training / renders never call it."""
    _DEV["live"] = True


def device():
    """The torch.device the net works on: the graphics card (CUDA or ROCm) when PyTorch has one; in the live app else
    the CPU (or after `use("cpu")` / CONDUCTOR_DEVICE=cpu). Outside the live app no card is an error: training never
    falls back to the processor."""
    import torch
    if _DEV["dev"] is None:
        cpu = os.environ.get("CONDUCTOR_DEVICE", "").strip().lower() == "cpu" or not _cuda_ok()
        if cpu and not _DEV["live"]:
            raise RuntimeError("no graphics card PyTorch can use (CUDA / ROCm): training and renders run on the "
                               "graphics card only")
        _DEV["dev"] = torch.device("cpu" if cpu else "cuda")
        if cpu:
            _cpu_threads()
    return _DEV["dev"]


def same(a, b) -> bool:
    """Two torch devices are the same place ("cuda" and "cuda:0" are: an unindexed device is the current one)."""
    return a.type == b.type and (a.index is None or b.index is None or a.index == b.index)


def use(dev):
    """Live: the net's work goes to this device from now on ("cuda" / "cpu"); caches made on the other one are dropped."""
    import torch
    d = torch.device(dev)
    if _DEV["dev"] is not None and not same(_DEV["dev"], d):
        release()
    _DEV["dev"] = d
    if d.type == "cpu":
        _DEV["live"] = True                  # (only the live app ever moves to the processor)
        _cpu_threads()
    return d


def on_gpu() -> bool:
    return device().type == "cuda"


def amp(dtype=None):
    """autocast (bfloat16 where the card has it, else float16) on the graphics card; on the processor nothing: float32."""
    import torch
    if on_gpu():
        if dtype is None:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast("cuda", dtype=dtype)
    return contextlib.nullcontext()


def _cpu_threads() -> None:
    """The net on the processor: a few cores (the app limits its other maths to one thread; the game needs the rest)."""
    try:
        import torch
        n = int(os.environ.get("CONDUCTOR_CPU_THREADS") or max(1, min(4, (os.cpu_count() or 2) // 2)))
        torch.set_num_threads(n)
    except Exception:
        pass


def free_mb() -> int | None:
    """Free VRAM on the card as the driver sees it (all processes); None without a card (or on the CPU)."""
    if shutil.which("nvidia-smi"):
        for _ in range(3):
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=20).stdout
                return int(out.split()[0])
            except Exception:
                pass
    try:                                     # 2026-12-09: nvidia-smi can stall under load - ask the driver via torch
        import torch                         # (also the only way on AMD / ROCm)
        if torch.cuda.is_available():
            return int(torch.cuda.mem_get_info()[0] // 2 ** 20)
    except Exception:
        pass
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
    try:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:                        # a card that just failed (the CPU fallback releases it)
        pass


@contextlib.contextmanager
def job(name: str, need_mb: int = 2000):
    import torch
    f = free_mb()
    if f is not None and f < need_mb:
        print(f"[gpu] {name}: only {f} MB VRAM free (wants {need_mb}); running with smaller batches", file=sys.stderr, flush=True)
    t0 = time.time()
    gpu = _cuda_ok()
    if gpu:
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            gpu = False
    try:
        yield
    finally:
        peak = 0.0
        if gpu:
            try:
                peak = torch.cuda.max_memory_allocated() / 2**20
            except Exception:
                pass
        release()
        print(f"[gpu] {name}: done in {time.time() - t0:.0f}s, peak {peak:.0f} MB, released", file=sys.stderr, flush=True)
