# Architecture (v0.5.1, December 2026)

Conductor is an app with **one neural network** in it, the **Conductor net**. In missions the net chooses the music. Around it sits ordinary code: song processing, the player that renders the blends, and a rule-based director that covers everything the net doesn't.

The net trains itself. It replays recorded missions, proposes moves, hears them rendered on the GPU, and learns from teacher networks that score them. The teachers are used in training only and never ship.

- What it should sound like, and how that is checked: [goals.md](goals.md)
- The training plan, the research behind it and the results of earlier passes: [self_training_plan.md](self_training_plan.md)

## At runtime

```
 Darktide ─▶ Lua mod ─▶ events.jsonl ─▶ GameState + profile ─┐
                                                             ▼
                          ┌── in a mission ───────▶ NetDirector ── Conductor net: every 2 s
                          │                             │  (any error, an unknown song, no suitable card)
 app.py (main loop) ──────┤                             ▼
                          ├── same mission, net off ▶ StateDirector (rules)
                          └── hub, menus, loading ──▶ Director (picks the song) + the same long blends
                                                        │
                                                        ▼  Cue: song, position, blend, beat
                                              LocalPlayer ─▶ routes.py renders the blend ─▶ speakers
                                                        ▲
                                              mix layer (app.py): ducking, rests, volume
```

### Who decides

| Where | Decides | Code |
|---|---|---|
| Missions, NVIDIA card with 8 GB or more | the Conductor net | `conductor/net_director.py` |
| Missions otherwise, the first seconds of every mission, and after repeated net errors | the state director: calm / fight / horde / boss rules | `conductor/states.py` |
| Hub, menus, loading screens | the first director picks the song. `StateDirector._long_blend` turns its changes into 4 or 8-bar layered blends. | `conductor/director.py`, `conductor/states.py` |
| Cutscenes | nobody: the music pauses and the game's own plays | `conductor/app.py` |
| Standalone (tabletop) page | the net, fed made-up telemetry for the button pressed, or the state director | `conductor/standalone.py`, `conductor/standalone_net.py` |

### One decision by the net

Every 2 seconds, with only the past 10 seconds of the game to go on:

1. **Candidates.** Keep going, change the stems, move inside the song (its own jump points and build-ups, or a blend to a bigger part, a calmer part or a loop of this one), or blend into another song of the playing playlist.
2. **Filters** (`beatlock.py`, `stem_room.py`, and the switches below). A layered blend is only offered when both beat grids are steady and the tempos meet. A stem is only cut when the song isn't already dropping it.
3. **Render.** Each candidate is composed on the GPU from the songs' stem spectrograms, so the net judges how it would sound.
4. **Score.** The net returns three things from one pass:
   - a score per candidate;
   - whether the game calls for a move now;
   - live gains for drums, bass and everything else.
5. **Act.** If the "move now" output clears its threshold and 8 seconds have passed since the last move, the best candidate becomes a `Cue`. The stem gains ride between moves.

**The network** (`conductor/nn/conductor_net.py`) is small: about 380,000 weights in a 1.5 MB file. It is a convolution, a 3-layer transformer over 0.4 s ticks, and three output heads. Its inputs per tick are the game's telemetry, the move, the rendered sound, and where the song is in its own structure. On top of those come six numbers on how well the two songs match and how due a change is.

**Switches.** The rules a net was trained with are saved next to it in `<model>.env.json` and loaded with it (`app.net_switches`), so a net never plays by rules it didn't learn.

"Intensity" always means the crowd: enemies within 20 m against their recent peak, eased. The game's own state label is not used for it. A boss is the one exception and always gets the most intense music.

### Blends

`conductor/routes.py` renders every change into audio ahead of the beat it starts on. A layered blend hands the drums, bass and melody over separately, locked to the beat. A vocal guard keeps two singers from overlapping. When a blend can't be built in time, the player moves it to a later bar before it falls back to something simpler.

### The mix layer

Ducking is done in `app.py`. It is not part of any model. The mod sends how near each speaker is, and the dip follows that distance: radio lines count in full, and a voice out of earshot does nothing. Specials and monsters duck the music the same way.

### Action log and exact rebuild

The live player logs every input it receives, stamped with the output sample it takes effect at, plus a loudness fingerprint of each audio block. No audio is recorded. `conductor/reconstruct.py` runs the same player code on that log and checks every block against its fingerprint.

## Song processing

`conductor/ingest.py` runs once per song. `addlist.py` starts it when a playlist is added.

1. Loudness and energy analysis (librosa, in parallel)
2. Beats, downbeats and stems on the GPU (`ml_pass.py`)
3. Sections (`allin1_pass.py`)
4. Loops, hits, jump points, call-outs and one beat grid per song, fitted to its drums (`beatgrid.py`)
5. What the net needs: stem spectrograms, timbre, structure and an event map of every bar (`nn/song_prep.py`)

Without an NVIDIA card the GPU steps run on the processor, more slowly. Worker processes go through `jitcache.py`: one process fills numba's compile cache and the others only read it, and a worker that dies can't hang the job.

## Training

```
 recorded missions ─▶ the net proposes moves ─▶ GPU renders them ─▶ teachers score them ─▶ the net learns
        ▲                                                                                      │
        └───────────────── gate: held-out trainer ratings + goal check in the real app ◀───────┘
```

### Teachers (never shipped)

| Teacher | What it knows | Code |
|---|---|---|
| Judge | what the trainer's ratings call Good and Bad, with the reasons. An ensemble of five. | `nn/decisions.py`, `nn/judge_bench.py` |
| MERT and its student | what music sounds like. The student reproduces MERT's description from the rendered spectrograms. | `nn/mert.py`, `nn/mert_student.py` |
| SeamNet | whether audio sounds like a real song or like a join | `nn/seam.py`, `nn/seam_ft.py` |
| Song event map | the moves songs already make inside themselves: builds, drops, fills, breakdowns | `nn/song_events.py`, `nn/move_catalogue.py` |

On top of these come reward terms for matching the crowd's level, looping at the right time, and changing song when it is due.

### Data

| Source | Used for |
|---|---|
| `recordings/*.jsonl`: mission telemetry | self-training and the goal check |
| `review/ab/answers.json`: trainer ratings | the judge and the gate. They are an anchor and are never asked for twice. |
| Stem-split songs | rendering candidates, SeamNet, the event map |
| Darktide's own music rules, decoded from your own copy of the game | real "good blend" examples |

In-game thumbs up/down are **not** used. They are given mid-fight and are too noisy.

### Before a net goes live

1. **Paired gate** (`nn/gate_compare.py`): both nets answer the same held-out rated pairs. Only the pairs where they disagree count.
2. **Goal check in the real app** (`nn/live_eval.py`): a recorded mission plays through the unmodified app in real time, and the goals in [goals.md](goals.md) are ticked from what it did.
3. **Listening.** The gate is small and doesn't hear everything, so the ear has the last word. The current net, pass 11, was chosen that way.

## Commands

```
python -m conductor.nn.teacher_check all                        # are the teachers fit to teach? run before a pass
python -m conductor.nn.conductor_net run all <songs> <steps> <copies> <every_s> <fold|-> <rounds> <polite|full|live>
python -m conductor.nn.gate_compare <model A> <model B>         # is B really better than A?
python -m conductor.nn.live_eval <model.pt> <recording> <mission>     # goal ticks from the real app, silent, in real time
python -m conductor.net_director snippet <recording> [mission] [start_s] [minutes]
python -m conductor.nn.goal_check [snippet.json]                # print the ticks
python -m conductor.reconstruct rebuild [session]               # rebuild what a session played
```

Training is batched PyTorch on CUDA. Each job loads its models, runs, and frees them (`nn/gpu.py`).

Trained weights (`models/`) and all data (`cache/`, `review/`, `recordings/`) are git-ignored. The release zip includes the trained Conductor net and no teachers.
