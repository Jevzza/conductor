r"""Build the drop-in mod folder (build/conductor) and its zip from this repo.

    python packaging/build_dist.py [pack] [--net models/<net>.pt]

Needs build/conductor/runtime/ first (see packaging/README-build.md): the Windows embeddable Python 3.13
with pip in runtime/python, ffmpeg.exe + ffprobe.exe in runtime/bin, and the wheels pip can't fetch
or the bundled Python can't build (madmom, beat-this, antlr4) in runtime/wheels. Regenerates app/conductor (made portable), app/natten (NATTEN
shim), app/seed (trained models, if you have them in cache/), app/shipped (the Conductor net) and scripts/ (the mod Lua).
"""
import glob
import json
import os
import re
import shutil

DEV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIVE_MOD = os.path.join(DEV, "mod")
DIST = os.path.join(DEV, "build")
PACK = os.path.join(DEV, "packaging")
OUT = os.path.join(DIST, "conductor")
EXTRA = os.path.join(PACK, "src_extra")
DEV_ONLY = {"moments.py", "review_server.py", "live_replay.py", "mark_audition.py",     # trainer, capture, marks audition
            # 2026-12-20: the old rule director and its taste / join models: training-data tools only, the app never runs them
            "states.py", "director.py", "ab.py", "planmodel.py", "joinmodel.py", "ratedjoins.py"}
SEED = [os.path.join("live", "policy.json"), os.path.join("live", "model_styles.json")]   # the live player's join styles

# The Conductor net: code the live path and song processing reach (conductor/nn), and the files it opens. Training-only
# teachers (judge, MERT, SeamNet, state teacher) and their modules stay here; check_app() fails when a shipped module
# needs something that isn't on these lists.
NN = ["__init__", "ahead", "airlock", "beatlock", "conductor_net", "decisions", "event_feats", "feedback", "foresee", "gpu",
      "gpu_render", "gpu_routes", "heard", "loops", "mission_end", "seam", "selftrain", "shadow", "song_events", "song_prep", "state_in",
      "stem_room", "thoughts", "tiers", "wave"]      # 2026-12-20: + what the live net reads since passes 14-22
# put in data/ by boot.shipped() at every start (seed files are only put there once): an updated package updates them
NET = ["models/conductor_net.pt", "models/conductor_net.env.json", "cache/nn/gpu_render_check.json"]
SHIP = {"net": "models/conductor_net.pt"}     # --net: package this one (with its own .env.json) instead of the installed net
NET_KEYS = ("loudness", "low", "mid", "high", "flux")      # what selftrain._calib reads of the render check
# function-level imports of modules that don't ship: training, trainer and review code paths the app never runs
DEV_CALLS = {"net_director.py", "nn/conductor_net.py", "nn/selftrain.py", "nn/shadow.py", "nn/airlock.py", "nn/mission_end.py",
             "nn/tiers.py", "nn/feedback.py", "routes.py"}      # feedback: set_hub() labels training data; routes: candidates() / features() feed the training sets only

H = '__import__("conductor._home", fromlist=["HOME"]).HOME'


def rep(s, a, b, name, count=1):
    n = s.count(a)
    assert n == count, f"{name}: expected {count} of {a[:70]!r}, found {n}"
    return s.replace(a, b)


def _from_strip(m):
    names = {n.split(" as ")[0].strip() for n in m.group(2).split(",")}
    return f"from {m.group(1)}strip import {m.group(2)}" if names <= STRIP else m.group(0)


STRIP = {"PRE_S", "POST_S", "STEP", "_presence", "_strip"}


def build_app():
    pkg = os.path.join(OUT, "app", "conductor")
    if os.path.isdir(pkg):
        shutil.rmtree(pkg)
    os.makedirs(pkg)
    for f in glob.glob(os.path.join(DEV, "conductor", "*.py")):
        if os.path.basename(f) not in DEV_ONLY:
            shutil.copy2(f, pkg)
    for f in ("_home.py", "boot.py"):
        shutil.copy2(os.path.join(EXTRA, f), pkg)
    os.makedirs(os.path.join(pkg, "nn"))
    for m in NN:
        shutil.copy2(os.path.join(DEV, "conductor", "nn", m + ".py"), os.path.join(pkg, "nn"))
    for f in glob.glob(os.path.join(pkg, "*.py")) + glob.glob(os.path.join(pkg, "nn", "*.py")):
        name = os.path.relpath(f, pkg).replace(os.sep, "/")
        if name in ("_home.py", "boot.py"):
            continue
        s = open(f, encoding="utf-8").read()
        if name.startswith("nn/"):                 # one folder deeper: conductor/nn/x.py -> the repo folder
            s = s.replace("os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))", H)
        s = s.replace("os.path.dirname(os.path.dirname(os.path.abspath(__file__)))", H)
        # what the live net takes from moments.py (the trainer's clip maker, not shipped) is defined in strip.py
        s = re.sub(r"from (\.+)moments import ([\w, ]+?)(?=\s*(?:#.*)?$)", _from_strip, s, flags=re.M)
        s = s.replace('os.path.join(HERE, ".venv-ml", "Scripts", "python.exe")', "sys.executable")
        s = s.replace("os.path.join(" + H + ', ".venv-ml", "Scripts", "python.exe")', "sys.executable")
        if "sys.executable" in s and not re.search(r"^import sys$", s, re.M):
            s = rep(s, "import os\n", "import os\nimport sys\n", name)
        if name == "addlist.py":
            # the game's mods path is ~100 chars; "all artists - title" overflowed Windows' 260-char limit
            # (os.stat failed on a 4-artist GTA VI track in testing). Main artist + capped filename.
            s = rep(s, '"{artists} - {title}.{output-ext}"', '"{artist} - {title}.{output-ext}"', name, 2)
            s = rep(s, '*url_args, "--output", out_t]', '*url_args, "--output", out_t,\n                             "--max-filename-length", "80"]', name)
            # spotDL keeps its config + temp downloads in ~/.spotdl: keep them inside the mod folder
            s = rep(s, '''                            env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    info = {''', '''                            env={**os.environ, "PYTHONIOENCODING": "utf-8",
                                 "USERPROFILE": os.path.join(HERE, "spotdl_home")})
    info = {''', name)
            s = rep(s, '''    os.makedirs(DATA, exist_ok=True)
''', '''    os.makedirs(DATA, exist_ok=True)
    os.makedirs(os.path.join(HERE, "spotdl_home"), exist_ok=True)
''', name)
            s = rep(s, '    lock = os.path.join(HERE, "cache", "ingest.lock")',
                    '    os.makedirs(os.path.join(HERE, "cache"), exist_ok=True)\n    lock = os.path.join(HERE, "cache", "ingest.lock")', name)
        if name == "playlists.py":          # data/playlists (HERE = data/ in the drop-in)
            assert '_load().get("playlists_dir") or os.path.join(HERE, "playlists")' in s, "playlists DATA default"
        if name == "app.py":
            assert 'r"D:' not in s, "app.py: music default should be empty"
            s = rep(s, '''    if not lib.tracks:
        print(f"No playable audio found in {music}")
        return
''', open(os.path.join(EXTRA, "app_idle_call.py.txt"), encoding="utf-8").read(), name)
            s = rep(s, "def _taper(slider: float) -> float:",
                    open(os.path.join(EXTRA, "app_idle_defs.py.txt"), encoding="utf-8").read() + "def _taper(slider: float) -> float:", name)
        left = [l for l in s.splitlines() if re.search(r'r"[A-Z]:\\(programs|Music)', l) and not l.lstrip().startswith(("#", "main(", "files =", "lib =", "FOLDERS"))]
        open(f, "w", encoding="utf-8").write(s)
        if left and name not in ("ab.py", "changelog.py", "joinmodel.py"):
            print("  note:", name, "still has", left[:2])
    nat = os.path.join(OUT, "app", "natten")
    if os.path.isdir(nat):
        shutil.rmtree(nat)
    shutil.copytree(os.path.join(PACK, "natten"), nat,
                    ignore=shutil.ignore_patterns("__pycache__"))
    seed = os.path.join(OUT, "app", "seed", "cache")
    if os.path.isdir(os.path.dirname(seed)):            # only what SEED names: older builds left the rule director's models here
        shutil.rmtree(os.path.dirname(seed))
    for rel in SEED:
        if not os.path.exists(os.path.join(DEV, "cache", rel)):
            print("  no trained", rel, "- the build ships without it (the app starts untrained)")
            continue
        os.makedirs(os.path.dirname(os.path.join(seed, rel)), exist_ok=True)
        shutil.copy2(os.path.join(DEV, "cache", rel), os.path.join(seed, rel))
    build_net()
    # the game profile turns telemetry into the states the net and the director read: it belongs to the code
    prof = os.path.join(OUT, "app", "shipped", "profiles")
    os.makedirs(prof, exist_ok=True)
    shutil.copy2(os.path.join(DEV, "profiles", "darktide.json"), prof)
    check_app()


def build_net():
    """app/shipped: the Conductor net with the rules it was trained with and the renderer's calibration. All or nothing:
    a net without its rules file plays by other rules than it learned."""
    dst = os.path.join(OUT, "app", "shipped")
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    src = {r: r for r in NET}
    src["models/conductor_net.pt"] = SHIP["net"]
    src["models/conductor_net.env.json"] = SHIP["net"][:-3] + ".env.json"
    gone = [s for s in src.values() if not os.path.exists(os.path.join(DEV, s))]
    if gone:
        print("  no Conductor net in this build (missing", ", ".join(gone) + "): Conductor stays off (the game's music plays)")
        return
    for rel in NET:
        out = os.path.join(dst, rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        shutil.copy2(os.path.join(DEV, src[rel]), out)
    # only the calibration of the render check; its test report stays home
    p = os.path.join(dst, "cache", "nn", "gpu_render_check.json")
    c = json.load(open(p, encoding="utf-8"))
    with open(p, "w", encoding="utf-8") as fh:
        json.dump({k: {"calibration": c[k]["calibration"]} for k in NET_KEYS}, fh, indent=1)
    print("  Conductor net:", ", ".join(f"{r} ({os.path.getsize(os.path.join(dst, r)) / 1e3:.0f} KB)" for r in NET))


def check_app():
    """Every conductor.* import of the built code must be in the build (training-only paths excepted: DEV_CALLS), and
    nothing may name a folder of the machine it was built on."""
    import ast
    pkg = os.path.join(OUT, "app", "conductor")
    have = {os.path.relpath(p, pkg).replace(os.sep, "/")[:-3] for p in
            glob.glob(os.path.join(pkg, "*.py")) + glob.glob(os.path.join(pkg, "nn", "*.py"))}
    bad = []
    for m in sorted(have):
        src = open(os.path.join(pkg, m + ".py"), encoding="utf-8").read()
        tree = ast.parse(src, m)
        inside = {id(n) for fn in ast.walk(tree) if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
                  for n in ast.walk(fn)}
        inside |= {id(n) for blk in tree.body if isinstance(blk, ast.If) and "__main__" in ast.unparse(blk.test)
                   for n in ast.walk(blk)}                 # a module's own command line: dev use, like a function
        here = ["nn"] if m.startswith("nn/") else []
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.level:
                base = here[:len(here) - n.level + 1] if n.level <= len(here) + 1 else None
                full = "/".join((base or []) + (n.module.split(".") if n.module else []))
            elif isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "conductor":
                full = "/".join(n.module.split(".")[1:])
            else:
                continue
            want = [full] if full not in ("", "nn") else [(full + "/" if full else "") + a.name for a in n.names]
            for w in want:
                if w in have or w == "nn" or w + "/__init__" in have or not os.path.exists(os.path.join(DEV, "conductor", w + ".py")):
                    continue                       # shipped, or a name from a package's __init__
                name = m + ".py"
                if os.path.basename(w) + ".py" in DEV_ONLY and not (id(n) in inside and name in DEV_CALLS):
                    bad.append(f"{name}:{n.lineno} imports {w}, a DEV_ONLY module (old director / trainer code)")
                    continue
                if id(n) not in inside or name not in DEV_CALLS:
                    bad.append(f"{name}:{n.lineno} imports {w}, which doesn't ship")
        if "os.path.abspath(__file__)" in src and m not in ("_home", "ingest", "nn/conductor_net"):   # (it hashes its own source)
            bad.append(f"{m}.py works out its folder from __file__: the builder didn't make it portable")
    if bad:
        raise SystemExit("build stopped:\n  " + "\n  ".join(bad))


def build_linux():
    """linux/launch.sh (Steam launch option) + runtime/requirements-linux.lock (the Windows lock minus
    torch/madmom, which boot installs per graphics card / from wheels-linux)."""
    os.makedirs(os.path.join(OUT, "linux"), exist_ok=True)
    sh = open(os.path.join(EXTRA, "linux", "launch.sh"), encoding="utf-8").read().replace("\r\n", "\n")
    open(os.path.join(OUT, "linux", "launch.sh"), "w", encoding="utf-8", newline="\n").write(sh)
    lock = open(os.path.join(OUT, "runtime", "requirements.lock"), encoding="utf-8").read().splitlines()
    keep = [l for l in lock if l.strip() and not l.startswith(("#", "--", "torch==", "torchaudio==", "madmom=="))]
    open(os.path.join(OUT, "runtime", "requirements-linux.lock"), "w", encoding="utf-8", newline="\n").write(
        "# Linux: boot.py installs torch (per graphics card) and madmom separately\n" + "\n".join(keep) + "\n")
    wl = os.path.join(EXTRA, "linux", "wheels")
    if os.path.isdir(wl):
        shutil.copytree(wl, os.path.join(OUT, "runtime", "wheels-linux"), dirs_exist_ok=True)


def build_mod():
    """mod/ is already path-free: copy it as it is."""
    shutil.copy2(os.path.join(LIVE_MOD, "conductor.mod"), OUT)
    dst = os.path.join(OUT, "scripts")
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    shutil.copytree(os.path.join(LIVE_MOD, "scripts"), dst, ignore=shutil.ignore_patterns("*.bak*"))
    rt = os.path.join(OUT, "runtime")
    os.makedirs(rt, exist_ok=True)
    for f in ("requirements.lock", "requirements.top.txt"):
        shutil.copy2(os.path.join(PACK, "runtime", f), rt)
    shutil.copy2(os.path.join(EXTRA, "sitecustomize.py"), os.path.join(rt, "python"))     # never the player's own packages


STANDALONE_CMD = r"""@echo off
rem Conductor standalone - no game needed (tabletop / D&D): a page with Calm / Tension / Fight / Horde / Boss.
rem Leave this window open while you play; close it to stop. Add --lan to control it from a phone or tablet.
rem The page (http://127.0.0.1:8770) opens by itself once Conductor is up.
cd /d "%~dp0"
title Conductor standalone
"runtime\python\python.exe" -m conductor.boot standalone %*
if errorlevel 1 pause
"""


def build_standalone():
    open(os.path.join(OUT, "Conductor Standalone.cmd"), "w", encoding="utf-8", newline="\r\n").write(STANDALONE_CMD)


WHEELS = ("madmom", "beat_this", "antlr4_python3_runtime")     # not on PyPI as wheels: a first install can't do without them


def pack(zip_path=os.path.join(DIST, "conductor.zip")):
    """The shippable zip: the mod folder WITHOUT installed packages (first launch installs them),
    without data/ contents (the user's), without caches. Unzips to a 'conductor' folder."""
    import time
    import zipfile
    for w in WHEELS:      # 2026-12-22: antlr4 is source-only on PyPI and the embeddable Python can't build it: first installs failed
        if not glob.glob(os.path.join(OUT, "runtime", "wheels", w + "-*.whl")):
            raise SystemExit(f"pack stopped: no {w} wheel in runtime/wheels (see packaging/README-build.md)")
    site = os.path.join(OUT, "runtime", "python", "Lib", "site-packages")
    n = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for root, dirs, files in os.walk(OUT):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            rel_root = os.path.relpath(root, OUT)
            if rel_root == "data" or rel_root.startswith("data" + os.sep):
                dirs[:] = []
                continue
            if root.startswith(site):
                top = os.path.relpath(root, site).split(os.sep)[0]
                if top != "." and not (top == "pip" or (top.startswith("pip-") and top.endswith(".dist-info"))):
                    dirs[:] = []
                    continue
                if top == ".":
                    dirs[:] = [d for d in dirs if d == "pip" or (d.startswith("pip-") and d.endswith(".dist-info"))]
                    files = []
            if root == os.path.join(OUT, "runtime", "python", "Scripts"):
                files = [f for f in files if f.lower().startswith("pip")]
            for f in files:
                p = os.path.join(root, f)
                arc = os.path.join("conductor", os.path.relpath(p, OUT)).replace(os.sep, "/")
                if f.endswith(".sh"):                     # keep it executable when unzipped on Linux
                    zi = zipfile.ZipInfo(arc, date_time=time.localtime(os.path.getmtime(p))[:6])
                    zi.create_system, zi.external_attr, zi.compress_type = 3, (0o100755 << 16), zipfile.ZIP_DEFLATED
                    z.writestr(zi, open(p, "rb").read())
                else:
                    z.write(p, arc)
                n += 1
        z.write(os.path.join(PACK, "README.txt"), "conductor/README.txt")
        z.write(os.path.join(DEV, "INSTALL.md"), "conductor/INSTALL.md")
        z.writestr("conductor/data/README.txt", "Your settings, playlists and logs live here. Safe to keep when updating Conductor.\n")
    print(f"packed {n} files -> {zip_path} ({os.path.getsize(zip_path) / 1e6:.0f} MB)")


if __name__ == "__main__":
    import sys
    if "--net" in sys.argv:
        SHIP["net"] = sys.argv[sys.argv.index("--net") + 1].replace("\\", "/")
        if not SHIP["net"].endswith(".pt") or not os.path.exists(os.path.join(DEV, SHIP["net"])):
            raise SystemExit("--net: no such net in this repo: " + SHIP["net"])
    build_app()
    build_mod()
    build_linux()
    build_standalone()
    print("built", OUT)
    if "pack" in sys.argv[1:]:
        pack()
