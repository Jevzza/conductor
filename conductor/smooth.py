"""2026-12-21: no gaps in the live music. Three real missions had 18 gaps of 0.2-0.3 s: the audio callback runs Python, so
whatever holds the interpreter for longer than the sound card's buffer is heard.

- Python's memory sweep stopped every thread for up to 180 ms (all the song data was looked through again and again). The
  loaded data is set aside (gc.freeze) and the sweep runs here, small, every EVERY_S s.
- Under a game that uses every core, a thread of ours that held the interpreter could itself be kept waiting: the app
  runs a step above normal priority (it uses about one core).
- "Is the game still running?" (tasklist, every 3 s) ran inside the main loop and held up every reaction meanwhile: Ask
  runs it on the side and gives the last answer."""
from __future__ import annotations

import gc
import os
import threading
import time

EVERY_S = 5.0
KEEP_MS = 8.0                       # a sweep longer than this: what survived it is set aside too
_st = {"on": False, "at": 0.0, "frozen": 0}


def start() -> None:
    """The live app only, before anything heavy loads."""
    gc.disable()
    _st.update(on=True, at=time.monotonic())
    if os.name == "nt":
        try:
            import ctypes
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = ctypes.c_void_p
            k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x00008000)      # ABOVE_NORMAL
        except Exception as e:
            print("priority not set:", repr(e), flush=True)


def tidy(now: float, silent: bool = False) -> None:
    """Called by the main loop. silent: no music is heard, so everything set aside may be looked through again."""
    if not _st["on"] or now - _st["at"] < EVERY_S:
        return
    _st["at"] = now
    if silent and _st["frozen"]:
        gc.unfreeze()
        _st["frozen"] = 0
    t = time.perf_counter()
    gc.collect()
    if (time.perf_counter() - t) * 1000 > KEEP_MS:
        gc.freeze()
        _st["frozen"] = gc.get_freeze_count()


class Ask:
    """A slow yes / no question asked on the side: the call returns the last answer (True until there is one)."""

    def __init__(self, fn):
        self.fn, self.last, self._busy = fn, True, False

    def __call__(self) -> bool:
        if not self._busy:
            self._busy = True
            threading.Thread(target=self._run, daemon=True, name="ask").start()
        return self.last

    def _run(self) -> None:
        try:
            self.last = bool(self.fn())
        except Exception:
            self.last = True
        finally:
            self._busy = False
