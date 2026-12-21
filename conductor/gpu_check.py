"""Can the Conductor net use this PC's graphics card? (2026-12-20, for AMD / Linux testers)

  python -m conductor.gpu_check          (Linux drop-in mod: mods/conductor/linux/launch.sh check)

Prints a report and writes it to data/gpu_check.txt (CONDUCTOR_HOME/gpu_check.txt when that is set): the OS, the
PyTorch build (CUDA / ROCm (HIP) / CPU only), the cards PyTorch sees and their memory, environment variables that hide
cards, a small matrix product and a bfloat16 test on the card, the shipped net loaded, one dry decision timed on the
card and on the processor, what the app decides from all that (net_fits) and every error with its traceback.
Nothing in it names the user or the machine: the home folder and the Conductor folder are written as ~ and <conductor>.
Runs on the processor too (no card): it says so and still times the processor decision.
"""
from __future__ import annotations

import os
import platform
import re
import sys
import time
import traceback

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ENV = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL",
        "HSA_OVERRIDE_GFX_VERSION", "PYTORCH_ROCM_ARCH", "CONDUCTOR_DEVICE", "CONDUCTOR_NET", "CONDUCTOR_TORCH")


def out_path() -> str:
    return os.path.join(os.environ.get("CONDUCTOR_HOME") or os.path.join(HERE, "data"), "gpu_check.txt")


_MUSIC: list = []                                    # the playlists' folders (scrubbed: they can sit outside the home folder)


def _clean(text: str) -> str:
    """No personal paths: the Conductor folder, music folders and the home folder are replaced, and the user name only
    where it is a whole folder name in a path."""
    for p, to in [(HERE, "<conductor>")] + [(m, "<music>") for m in _MUSIC] + [(os.path.expanduser("~"), "~")]:
        if p and len(p) > 3:
            text = text.replace(p, to).replace(p.replace("\\", "/"), to)
    try:
        import getpass
        u = getpass.getuser()
        if u:
            text = re.sub(r"(?<=[\\/])" + re.escape(u) + r"(?=[\\/]|$)", "<user>", text, flags=re.M)
    except Exception:
        pass
    return text


def _step(lines: list, name: str, fn):
    """One check: its result lines, or the error with its traceback. Returns fn's value (None on error)."""
    lines.append(f"\n== {name}")
    try:
        v = fn()
        if isinstance(v, tuple) and len(v) == 2 and isinstance(v[1], list):
            v, more = v
            lines += ["  " + str(x) for x in more]
        return v
    except Exception:
        lines.append("  FAILED:")
        lines += ["    " + x for x in traceback.format_exc().rstrip().splitlines()]
        return None


def _system():
    return None, [f"OS: {platform.system()} {platform.release()} ({platform.machine()})",
                  f"Python: {platform.python_version()}",
                  f"/dev/kfd (AMD compute): {'present' if os.path.exists('/dev/kfd') else 'absent'}"
                  + (f", {'usable' if os.access('/dev/kfd', os.R_OK | os.W_OK) else 'NOT usable by this user (render group?)'}"
                     if os.path.exists("/dev/kfd") else "")] + \
        [f"env {k}={os.environ[k]!r}" for k in _ENV if k in os.environ] + \
        (["env: no variable hides or overrides cards"] if not any(k in os.environ for k in _ENV[:6]) else [])


def _torch():
    import torch
    hip, cu = getattr(torch.version, "hip", None), getattr(torch.version, "cuda", None)
    build = f"ROCm/HIP {hip}" if hip else f"CUDA {cu}" if cu else "CPU only"
    ok = torch.cuda.is_available()
    L = [f"torch {torch.__version__}, build: {build}", f"torch.cuda.is_available(): {ok}",
         f"cards PyTorch sees: {torch.cuda.device_count() if ok else 0}", f"CPU threads: {torch.get_num_threads()}"]
    if ok:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            arch = getattr(p, "gcnArchName", "") or f"compute {p.major}.{p.minor}"
            L.append(f"  [{i}] {p.name} ({arch}), {p.total_memory / 2**20:.0f} MB")
        free, total = torch.cuda.mem_get_info()
        L.append(f"  free on card 0: {free / 2**20:.0f} of {total / 2**20:.0f} MB")
    return ok, L


def _maths():
    import torch
    a, b = torch.randn(512, 512), torch.randn(512, 512)
    ref = a @ b
    t0 = time.perf_counter()
    g = (a.cuda() @ b.cuda())
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000
    err = float((g.float().cpu() - ref).abs().max())
    L = [f"float32 matmul 512x512: {ms:.1f} ms (first call), max error {err:.2e}" + (" OK" if err < 1e-2 else " WRONG")]
    if not torch.cuda.is_bf16_supported():             # (the live net uses float32 only; training wants bfloat16)
        return err < 1e-2, L + ["bfloat16: not supported by this card (skipped)"]
    bf = (a.cuda().bfloat16() @ b.cuda().bfloat16()).float().cpu()
    berr = float(((bf - ref).abs() / (ref.abs() + 1.0)).mean())
    return err < 1e-2 and berr < 0.05, L + [f"bfloat16 matmul: mean relative error {berr:.3f}" + (" OK" if berr < 0.05 else " WRONG")]


def _net_file():
    import torch
    path = os.environ.get("CONDUCTOR_MODEL") or os.path.join(HERE, "models", "conductor_net.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return True, [f"{os.path.relpath(path, HERE) if path.startswith(HERE) else os.path.basename(path)}: "
                  f"{os.path.getsize(path) / 2**20:.1f} MB, inputs {ck.get('F')}, stems head {bool(ck.get('stems'))}"]


def _library():
    from .app import load_config
    from .library import Library
    from . import playlists as pls
    cfg = load_config()
    lists = pls.all_playlists(cfg)
    cur = cfg.get("playlist") if cfg.get("playlist") in lists else next(iter(lists), None)
    music = lists.get(cur) if cur else cfg.get("music")
    _MUSIC.extend(os.path.abspath(f) for f in list(lists.values()) + [music] if f)
    lib = Library.build(music, os.path.join(HERE, "cache"), progress=lambda m: None, backfill=False, cached_only=True)
    return lib, [f"the playlist in use: {len(lib.tracks)} processed songs"]


def _dry(lib, dev: str):
    from .nn import gpu as GPU
    from .net_director import NetDirector, CPU_BUDGET_S
    GPU.use(dev)
    d = NetDirector(lib)
    try:
        s = d.dry_decision()
    finally:
        d._release()
    if s is None:
        return None, ["no song the net knows in this playlist: nothing to time (process a playlist first)"]
    ms = s * 1000
    verdict = "" if dev != "cpu" else (" - fast enough to play on the processor" if ms <= CPU_BUDGET_S * 1000
                                       else f" - TOO SLOW for the processor (budget {CPU_BUDGET_S * 1000:.0f} ms)")
    return ms, [f"one decision on the {'graphics card' if dev != 'cpu' else 'processor'}: {ms:.0f} ms{verdict}"]


def run() -> str:
    L = ["Conductor graphics card check", f"(written {time.strftime('%Y-%m-%d %H:%M')})"]
    from .app import net_switches
    from .nn import gpu as GPU
    GPU.live()
    net_switches()                                   # the rules the shipped net was trained with (as the app does)
    _step(L, "system", _system)
    gpu = _step(L, "PyTorch", _torch)
    if gpu:
        _step(L, "maths on the graphics card", _maths)
    _step(L, "the shipped net", _net_file)
    lib = _step(L, "songs", _library)
    gms = cms = None
    if lib is not None:
        if gpu:
            gms = _step(L, "dry decision on the graphics card", lambda: _dry(lib, "cuda"))
        cms = _step(L, "dry decision on the processor", lambda: _dry(lib, "cpu"))

    def _verdict():
        from .app import net_fits, on_cpu_instead
        from .net_director import CPU_BUDGET_S
        why = net_fits()
        V = [f"net_fits: {'OK - the graphics card can run the net' if why is None else why}"]
        if why is None:
            V.append("in the game: the net plays on the graphics card" + (
                "" if gms is not None else " (it could not be timed here - see above; if it fails in the game "
                                           "it moves to the processor and says so in the chat)"))
        elif on_cpu_instead(why):
            if cms is None:
                V.append("in the game: the net tries the processor (not timed here)")
            elif cms <= CPU_BUDGET_S * 1000:
                V.append("in the game: the net plays on the processor (the chat and the AI strip say CPU)")
            else:
                V.append("in the game: Conductor stays off (the processor is too slow) - the game's own music plays")
        else:
            V.append("in the game: Conductor stays off - the game's own music plays")
        return None, V
    _step(L, "verdict", _verdict)
    return _clean("\n".join(L) + "\n")


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    text = run()
    p = out_path()
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(text)
    except OSError as e:
        print(f"(could not write {os.path.basename(p)}: {e})")
    print(text)
    print(f"Report written to {_clean(p)}")


if __name__ == "__main__":
    main()
