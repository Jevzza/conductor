"""Worker processes that share numba's compile cache safely, and don't hang when one of them dies.

2026-12-12, first install: eight workers compiled librosa's beat tracker at once, into one cache. What they left there
crashed every later run (access violation), and multiprocessing.Pool waits forever for a worker that died. A lock around
the cache's writes didn't help. Now one process at a time fills the cache; workers side by side only read it.
"""
from __future__ import annotations

import os
import shutil

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(HERE, "cache", "numba")      # not the app's own (boot.py): the app may compile while songs are processed


def _read_only() -> None:
    try:
        from numba.core import caching
        caching.IndexDataCacheFile.save = lambda self, key, data: None
    except (ImportError, AttributeError):
        pass


def pool(procs: int, write: bool = False):
    """An executor (spawn: fork hung on Linux) whose futures fail at once when a worker dies."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    os.environ["NUMBA_CACHE_DIR"] = DIR
    return ProcessPoolExecutor(1 if write else max(1, procs), mp_context=get_context("spawn"),
                               initializer=None if write else _read_only)


def each(fn, items, procs: int = 8):
    """fn over items, results as they finish: the first alone (it fills the compile cache), the rest in parallel.
    If a worker dies, the cache is thrown away and what's left runs one at a time; an item that kills its worker again
    gives "FAIL ..." and the rest go on."""
    from concurrent.futures import as_completed
    from concurrent.futures.process import BrokenProcessPool
    items, left = list(items), []
    for ks in (range(min(1, len(items))), range(1, len(items))):
        if not ks:
            continue
        with pool(min(procs, len(ks)), write=ks[0] == 0) as ex:
            futs = {ex.submit(fn, items[k]): k for k in ks}
            for f in as_completed(futs):
                try:
                    r = f.result()
                except BrokenProcessPool:
                    left.append(futs[f])
                    continue
                yield r
    if not left:
        return
    print(f"a worker process died: compile cache cleared, {len(left)} left to do one at a time", flush=True)
    shutil.rmtree(DIR, ignore_errors=True)
    for k in sorted(left):
        with pool(1, write=True) as ex:
            try:
                r = ex.submit(fn, items[k]).result()
            except BrokenProcessPool:
                r = f"FAIL {os.path.basename(str(items[k]))}: the worker process died twice"
        yield r
