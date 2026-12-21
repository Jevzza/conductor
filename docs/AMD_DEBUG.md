# Debugging Conductor on an AMD graphics card (Linux)

This guide is for whoever (person or AI assistant) is getting the Conductor net to run on an AMD card. Read it top to bottom once. Every step says what to run and what to look for.

## 1. What Conductor is, in two lines

Conductor is a Darktide mod plus a Python app. The app runs one small neural network, the **Conductor net**, that picks the music live: which song or part plays next, how to blend into it, and how loud the drums, bass and melody are.

The net only **plays** on the player's PC. It is never trained there.

## 2. How the app chooses where the net runs

The order is: graphics card → processor → off.

1. **Graphics card.** PyTorch's `torch.cuda` API is used for both NVIDIA (CUDA) and AMD (ROCm/HIP). On AMD, `torch.version.hip` is set and `torch.cuda.is_available()` is still `True`. The card needs about 7.5 GB of memory or more.
2. **Processor.** This is used when there is no usable card, or when the card fails with a driver or ROCm error during a session. The processor must finish one decision in under 1 second (`CPU_BUDGET_S`), or Conductor turns itself off.
3. **Off.** The game's own music plays, and a chat line says why.

When the net runs on the processor, the game chat says `Conductor: the music net runs on the processor (graphics card: <reason>)` and the AI strip at the top of the screen shows **CPU**.

## 3. Files that matter (all under `mods/conductor/app/conductor/` in the installed mod, `conductor/` in the repo)

| File | What to look at |
|---|---|
| `nn/gpu.py` | The device helper: `device()` (the live device), `use("cuda"/"cpu")`, `on_gpu()`, `same(a, b)`, `live()`, `amp()`, `free_mb()`. Everything on the live path asks `device()` for its device. |
| `app.py` | The card check. `net_fits()` decides if the card can run the net. `_gpu_probe()` starts a small torch process to read the card. `_smi_mb()` is the backup that asks `nvidia-smi` / `rocm-smi`. `on_cpu_instead()` and `cpu_start()` handle the processor start. `_off()` turns Conductor off with a message. `NET_MIN_MB` is the memory limit. |
| `net_director.py` | The live player. `_load()` puts the net on the device. `card_error()` decides if an error is a card/driver error. `_gpu_failed()` moves the session to the processor. `_warm_cpu()` loads it on the processor in a background thread. `dry_decision()` times one decision. `CPU_BUDGET_S` is the processor time limit. |
| `nn/gpu_render.py`, `nn/event_feats.py`, `nn/seam.py`, `nn/song_events.py` | The maths each decision runs (song spectrograms, event features). They follow `device()`. |
| `gpu_check.py` | The diagnostic command (below). |
| `../../runtime/` and `packaging/src_extra/boot.py` | `torch_flavour()` picks the PyTorch build: `cu128` (NVIDIA), `rocm7.1` (AMD with `/dev/kfd`), or `cpu`. `CONDUCTOR_TORCH=rocm7.1` (or `cpu`) forces one. |
| `linux/launch.sh` | Starts the app beside the game. `launch.sh check` runs the diagnostic with the same environment. |

Training code (`nn/conductor_net.py` from its training functions on, `nn/rounds.py`, the teachers) is GPU-only on purpose. Don't change it, and don't make anything train on the processor.

## 4. Step 1: run the check

```
"<Darktide folder>/mods/conductor/linux/launch.sh" check
```

It prints a report and writes it to `mods/conductor/data/gpu_check.txt`. Home folders and user names are removed from it. It covers:
- the OS and Python;
- whether `/dev/kfd` exists and whether the user may use it (if not: add the user to the `render` and `video` groups, then log out and in);
- environment variables that hide cards (`HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`, `HSA_OVERRIDE_GFX_VERSION`, ...);
- the PyTorch version and build (it must say ROCm/HIP for AMD);
- each card's name, gfx architecture and memory;
- a small float32 and bfloat16 calculation on the card;
- loading the shipped net;
- one timed decision on the card and one on the processor;
- the final verdict: what the game will do.

A working report from an NVIDIA PC is in `gpu_check_reference.txt` next to this guide. Compare the two section by section; the first section that differs is where to start.

## 5. Step 2: common AMD problems and what to try

| What the report shows | Likely cause | Try |
|---|---|---|
| `build: CPU only` | The CPU build of PyTorch was installed (no `/dev/kfd` at install time, or the card isn't RX 7000/9000) | Fix `/dev/kfd` access, delete `mods/conductor/runtime/linux/venv`, start again; or force it with `CONDUCTOR_TORCH=rocm7.1` in the launch options. |
| ROCm build, `is_available(): False` | Driver / ROCm can't see the card | Check `/dev/kfd` permissions and the group membership. Check that nothing hides the card (`HIP_VISIBLE_DEVICES`). |
| The matmul fails with `hipError` / `invalid device function` | The card's gfx architecture isn't in the PyTorch ROCm build | Many RDNA2 cards work with `HSA_OVERRIDE_GFX_VERSION=10.3.0`; RDNA3 cards use `11.0.0`. Put it before the launch command. |
| bfloat16 fails, float32 works | Older card without bfloat16 | Fine: the live net uses float32 only. |
| The decision on the card fails, but it passes on the processor | A kernel the net needs is missing on this card | Copy the traceback from `data/cache/conductor.log`. In the game the session moves to the processor by itself. |
| Processor decision over 1000 ms | Slow processor | Conductor stays off on the processor. `CONDUCTOR_CPU_BUDGET_S=1.5` raises the limit (music reacts later). |

## 6. Logs

- `mods/conductor/data/cache/conductor.log`: the app's own log: the net's load/fail lines, its moves (`♪ ...`) and full tracebacks.
- `mods/conductor/data/launch.log`: the launcher and first-start setup. `data/boot.log`: boot progress.
- In the game: the AI strip shows `Z cpu` while the net runs on the processor. That and the `runs on the processor` line are the
  reliable signs of a fallback: on a fast processor the fallback still plays well, so it is easy to miss.
- The lines to search for:
  - `Conductor net: in charge`: the net is playing.
  - `runs on the processor`: it fell back.
  - `Conductor is off on this PC`: it gave up, with the reason.
  - `failed`: an error, with the traceback after it.

## 7. Testing a change

1. Edit the file in `mods/conductor/app/conductor/`. For a lasting fix, make the same edit in the repo.
2. Run `linux/launch.sh check` again.
3. Start the game and play a mission. Check `data/cache/conductor.log` for the lines above.
4. Unit tests, from the repo folder with any Python 3.13 that has torch: `python -m pytest -q tests/test_cpu_fallback.py`. They don't need a card.

## 8. Rules for changes

- Never make training run on the processor. Processor use is only for playing.
- Keep the music logic as it is. Change only how and where the net runs.
- Nothing personal in code, logs or commits: no names, emails, machine names or home paths.
- Send the fix back as a GitHub pull request against the Conductor repository, with what you changed and the `gpu_check.txt` before and after.

## 9. Tested cards

| Card | Result |
|---|---|
| AMD Radeon RX 9070-class (gfx1201, RDNA4, 16 GB), Linux, torch 2.11.0+rocm7.1 (2026-12-21) | Works out of the box: one decision 66 ms on the card (315 ms on the processor); a full session on the card, no fallback, no `HSA_OVERRIDE_GFX_VERSION` needed. |
| NVIDIA RTX 4090, Windows, torch 2.11.0+cu128 | One decision 178 ms on the card (793 ms on the processor). |

- The first decisions on a new AMD card are slower while MIOpen compiles its kernels; they are cached (`~/.cache/miopen`) for later runs.
- **Two AMD GPUs** (e.g. a Ryzen processor with integrated graphics): the check lists both. The net uses card `[0]`. If `[0]` is the
  integrated one, put `HIP_VISIBLE_DEVICES=<the big card's index>` in the launch options.
