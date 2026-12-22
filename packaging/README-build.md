# Building the drop-in mod

`packaging/build_dist.py` turns this repo into the folder players drop into `<Darktide>\mods\`, and optionally zips it.

```
python packaging/build_dist.py          # -> build/conductor
python packaging/build_dist.py pack     # -> build/conductor.zip as well
python packaging/build_dist.py pack --net models/<net>.pt   # package that net (and its .env.json) instead of models/conductor_net.pt
```

## One-time: the runtime

The build doesn't download anything. Put these in `build/conductor/runtime/` first:

| Path | What |
|---|---|
| `runtime/python/` | The **Windows embeddable Python 3.13** (python.org, "embeddable package, 64-bit"), with pip installed. Edit its `python313._pth` to read `python313.zip`, `.`, `Lib\site-packages`, `..\..\app`, `import site`. |
| `runtime/bin/` | `ffmpeg.exe` and `ffprobe.exe`, with the rubberband filter. Any recent full build works. |
| `runtime/wheels/` | Wheels pip can't fetch for Python 3.13 on Windows: **madmom** (build it from its git repo) and **beat-this** (`pip wheel git+https://github.com/CPJKU/beat_this`). Also **antlr4** (`pip wheel --no-deps antlr4-python3-runtime==4.9.3`): PyPI only has its source, and the embeddable Python can't build packages. Check a new lock file with `pip install --dry-run --only-binary=:all: --find-links runtime/wheels -r runtime/requirements.lock`, run with the bundled Python. |

The build copies `packaging/runtime/requirements.lock` next to them. On the player's first start, `conductor.boot` pip-installs from that lock file into `runtime/python` (about 3.5 GB, mostly CUDA PyTorch), so the zip itself stays small.

## Starting models

If `cache/live/` holds `policy.json` (the table of join styles the app reads when it renders blends) and `model_styles.json`, the build ships them in `app/seed` (`SEED` in `build_dist.py`). `boot.py` copies each of them to `data/` once and never overwrites it. Without them the app still works.

## The Conductor net

The build ships the net when these three files exist. If one is missing, the build says so and ships without the net.

| File | What |
|---|---|
| `models/conductor_net.pt` | The net, about 1.5 MB |
| `models/conductor_net.env.json` | The rules it was trained with. A net must never ship without its own. |
| `cache/nn/gpu_render_check.json` | The GPU renderer's calibration. Only the calibration numbers are copied. |

They go to `app/shipped`, together with the game profile. `boot.py` copies that folder to `data/` at every start, so an updated package replaces an older net. It also removes files that an older package put there and the new one no longer has.

- **Code:** the `NN` list in `build_dist.py` names the `conductor/nn` modules that ship. The build stops if a shipped module needs one that isn't on the list, or if one still works out its folder from `__file__`.
- **Teachers never ship:** the judge, MERT, SeamNet, the marker and the state teacher are only used in training. Song processing doesn't need them.
- **Per-song data** (`cache/nn/mel`, `song_struct.pkl`, `song_profiles.pt`, `song_events.pkl`) is made on the player's PC by `conductor.nn.song_prep`, the last step of song processing.
- **Switching on:** `config.json` has `"net_director": "auto"` by default. `app.net_fits()` asks PyTorch for each card's memory (7500 MB or more) and, on CUDA builds, its chip generation. It works on ROCm builds too. `false` switches Conductor off, `true` skips the check.
- **No net in the build:** if one of the three files is missing, Conductor stays off in that build and the game's music plays.

## Linux

`build_linux()` writes `linux/launch.sh` and `runtime/requirements-linux.lock`. On Linux, `launch.sh` sets up its own Python with uv on first launch and installs PyTorch for the graphics card it finds: CUDA for NVIDIA, ROCm for AMD Radeon RX 7000 / 9000, otherwise CPU. See `packaging/README.txt`.
