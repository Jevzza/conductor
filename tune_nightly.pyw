# Nightly self-scoring tuner (scheduled task "Conductor tune", 00:30). Waits while Darktide runs; never applies results.
import os, sys, runpy
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE); sys.path.insert(0, HERE)
log = open(os.path.join(HERE, "cache", "tune", "nightly.log"), "a", encoding="utf-8", buffering=1)
sys.stdout = sys.stderr = log
sys.argv = ["tune", "nightly", "240", "100", "60"]  # 2026-12-07: more missions -> 4 h, more windows
runpy.run_module("conductor.tune", run_name="__main__")
