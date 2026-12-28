# Architecture (v0.7)

Conductor is an app with **one neural network** in it, the **Conductor net**. It is the only thing that picks music, in missions and in the hub. Around it sits ordinary code: song processing, the player that renders the blends, and a mix layer for ducking and cutscenes.

The net trains itself in two stages. First it replays recorded missions, proposes moves, hears them rendered on the GPU, and learns from teacher networks that score them. Then it practises: it plays whole missions, and one score sheet says how each went. Teachers and score sheet are used in training only and never ship.

What it should sound like, and how that is checked: [goals.md](goals.md).

## At runtime

```
 Darktide ─▶ Lua mod ─▶ events.jsonl ─▶ GameState + profile ─┐
                                                             ▼
 app.py (main loop) ─────────────────────────────▶ NetDirector ── Conductor net: every 2 s
   one graphics-card check at start                     │
                                                        ▼  Cue: song, position, blend, timing
                                              LocalPlayer ─▶ routes.py renders the blend ─▶ speakers
                                                        ▲
                                              mix layer (app.py): speech ducking, cutscenes, volume
```

### Who decides

| When | What plays | Code |
|---|---|---|
| Nothing playing yet (app start, entering the hub) and the start of every mission, until the net has 10 s of game to read | a calm part of a random song from the playlist | `net_director.py` (`_calm_start`) |
| Missions and the hub, once the net has its first 10 s | the Conductor net | `net_director.py` |
| After a downvote | the song is masked out and the net picks again, at every decision until it has changed song | `net_director.py`, `downvotes.py` |
| The net fails (load or decision error) | Conductor fades out and the game's own music plays. The net is restarted after 10 s, then 20 s, doubling up to 2 min. | `net_director.py`, `app.py` |
| Cutscenes (and victory / defeat screens) | nobody: Conductor fades out and the game's own music plays | `app.py` |
| This PC has no graphics card that can run the net | Conductor stays off and the game's own music plays | `app.py` (`net_fits`) |
| Standalone (tabletop) page | the net, fed made-up telemetry for the button pressed. Without a usable net, a simple built-in director answers instead. | `standalone.py`, `standalone_net.py` |

**Graphics card check.** `app.net_fits()` asks PyTorch (in a child process, so the app holds no GPU memory) for each card's memory. It needs 7500 MB or more, and, on CUDA builds, a chip of compute capability 7.5 or newer (GTX 16 / RTX 20 and up). On ROCm builds (AMD, Linux) only the memory is checked. The ROCm build is verified on an RX 9070-class card (Linux). AMD on Windows is not supported.

`config.json` has `"net_director": "auto"` by default. `false` switches Conductor off. `true` skips the graphics card check. Anything else is `auto`.

### One decision by the net

Every 2 seconds, with only the past 10 seconds of the game to go on:

1. **Candidates.** Keep going; change the drums, bass and melody levels; move inside the song (its own jump points and build-ups, a blend to a bigger part, a calmer part or a loop of this one); put a short insert or a layer of the song's own hits and fills on top; or blend into another song of the playing playlist. Filters (`beatlock.py`, `stem_room.py` and the switches below) drop moves that can't land cleanly, for example a layered blend between songs whose beat grids don't match.
2. **Render.** Each candidate is composed on the GPU from the songs' spectrograms, so the net judges how it would sound.
3. **Score.** One pass of the net returns a score per candidate, live gains for drums, bass and melody, and, for nets trained with it, whether the game calls for a move now.
4. **Act.** The best candidate becomes a `Cue` (song, position, blend type, timing on the beat) for the player. The gains ride between moves. An insert can land over a blend that is already running.

**What goes in:** the game's telemetry timeline (enemies near and far, crowd, specials, boss, health, voices, the game's own music state; nets trained with the `CONDUCTOR_AIRLOCK` switch also get the airlock and start-zone telemetry), what is playing now (song, position, section, how long it has played), and the candidate songs and sections of the library, with how well each matches the playing song (tempo, key, timbre, how due a change is).

**What comes out, all from the same net:** which song and section next; how to blend into it (type and timing); live gains for drums, bass and melody.

**The network** (`conductor/nn/conductor_net.py`) is small: a convolution, a transformer over 0.4 s ticks and a few output heads. It ships as one file of about 2 MB.

**Switches.** The rules a net was trained with are saved next to it in `<model>.env.json` and set before the net loads, so a net never plays by rules it didn't learn. `nn/preflight.py` checks that file against the training run.

"Intensity" always means the crowd: enemies within 20 m against their recent peak, eased. The game's own state label is not used for it. A boss is the one exception and always gets the most intense music.

### The AI strip

`ai_strip.py` writes a small text file about ten times a second: the playing songs on two decks with their waveforms and parts, the blends, the net's next planned move, the layers on top, the crowd level and the game's moments. The mod draws it as an overlay at the top of the screen. It is display only and changes nothing about what plays.

### Blends

`conductor/routes.py` renders every change into audio ahead of the beat it starts on. A layered blend hands the drums, bass and melody over separately, locked to the beat. Nets trained with the `CONDUCTOR_BLEND_CTL` switch (the v0.7 net is one) also set each song's low and high EQ over a blend, choose 6-bar blends, and let one part carry on through a short join. A vocal guard (`vocals.py`) keeps two singers from overlapping. When a blend can't be built in time, the player moves it to a later bar before it falls back to something simpler.

### The mix layer

Speech ducking, cutscene fades, focus loss and volume are done in `app.py`. They are not part of the net. The mod sends how near each speaker is, and the dip follows that distance: radio lines count in full, and a voice out of earshot does nothing.

### Downvotes

`downvotes.py` keeps, per playlist, the songs the player downvoted. A downvote only excludes a song from that playlist and is never training data. The list is mirrored to a temp file for the mod's options page, where a song can be brought back.

### Action log and exact rebuild

The live player logs every input it receives, stamped with the output sample it takes effect at, plus a loudness fingerprint of each audio block. No audio is recorded. `conductor/reconstruct.py` runs the same player code on that log and checks every block against its fingerprint.

## Song processing

`conductor/ingest.py` runs once per song. `addlist.py` starts it when a playlist is added.

1. Loudness and energy analysis (librosa, in parallel)
2. Beats, downbeats and the split into drums, bass, vocals and other on the GPU (`ml_pass.py`)
3. Sections (`allin1_pass.py`)
4. Loops, hits, jump points, call-outs and one beat grid per song, fitted to its drums (`beatgrid.py`)
5. The drums and the drums + bass split again by BS-RoFormer SW (`splitter.py`), which is cleaner. The first split stays when the new one leaves the bass thin, or when there is no graphics card or room for it. `cache/stems/<key>_split.json` says which one a song has. This runs at the end of `stems_pass.py`, before the beat grid of step 4 is fitted.
6. What the net needs: spectrograms, timbre, structure and an event map of every bar (`nn/song_prep.py`)

Songs processed before v0.7 are split again only when the mod option for it is on (`addlist.redo_tick`): outside missions, one song at a time, then the net's data of that song is made again. A mission ends the job rather than suspending it, so it holds no graphics memory while you play.

Without a supported graphics card the GPU steps run on the processor, more slowly. Worker processes go through `jitcache.py`: one process fills numba's compile cache and the others only read it, and a worker that dies can't hang the job.

## Training

All training, rendering and scoring is batched PyTorch on CUDA. Each job loads its models, runs, and frees them (`nn/gpu.py`).

### Teachers (training only, never shipped)

| Teacher | What it knows | Code |
|---|---|---|
| Judge | what the maintainer's trainer ratings call good and bad, with the reasons. An ensemble. | `nn/decisions.py`, `nn/judge2.py`, `nn/judge_bench.py` |
| MERT and its student | what music sounds like. The student reproduces MERT's description from the rendered spectrograms. | `nn/mert.py`, `nn/mert_student.py` |
| SeamNet | whether audio sounds like a real song or like a join | `nn/seam.py`, `nn/seam_ft.py`, `nn/seam_v3.py` |
| Marker | where the maintainer's marks on mission footage say a transition belongs | `nn/marker.py`, `nn/marks.py`, `nn/mark_reward.py` |

On top of these come reward terms for matching the crowd's level, looping at the right time, and changing song when it is due.

### Data

| Source | Used for |
|---|---|
| `recordings/*.jsonl`: mission telemetry | self-training and the checks |
| `review/ab/answers.json`: trainer ratings | the judge and the gate. They are an anchor and are never asked for twice. |
| Songs split into drums, bass and the rest | rendering candidates, SeamNet, the event map |
| Darktide's own music rules, decoded from your own copy of the game (`tools/`) | real "good blend" examples |

### Self-training rounds (`nn/rounds.py`)

One round:

1. **Rollout.** The parent net plays every training mission through the live path.
2. **Train.** The decisions the parent took become the training moments (the state it had before deciding). The candidates are rendered on the GPU, the teachers score them, and the net learns. Before training, the **teacher exam** checks that the teachers themselves are fit to teach; if they fail, the round stops.
3. **Fit check.** The net must be within 10 points of its teachers (`nn/teacher_target.py`). If it isn't, the round stops.
4. **Scoreboard.** The new net plays held-out missions through the live path (`nn/scoreboard.py`).
5. **Decide.** The scoreboard compares it with the best net so far: improved, flat, mixed or worse. Two rounds in a row without "improved" end the pass (stop on plateau). Five rounds at most.

One change per round, so a result can be traced to its cause. Rounds stop while Darktide is running and can be resumed.

```
 recorded missions ─▶ the net proposes moves ─▶ GPU renders them ─▶ teachers score them ─▶ the net learns
        ▲                                                                                      │
        └──────── scoreboard on held-out missions: live-path renders, G1-G9 ticks ◀───────────┘
```

### Practice: learning from its own plays

The v0.7 net got a second stage on top of the rounds, with one score sheet instead of a lesson per goal:

1. **Play.** The net plays recorded missions through the live path and sometimes tries a move other than its first choice.
2. **Score.** What was then heard gets points from one sheet: does the music fit the fight, does an intense part start as the enemies arrive, was a change worth making, was a drop-out or a hit right for that moment.
3. **Learn.** Choices that earned more than expected become likelier, the others less likely (PPO, in small steps). Only the last layers learn, so what the net knows about music stays as it was.
4. **Check.** Every few rounds it plays missions it never practises on, without trying things. The best version is kept.

The points come after the choice, and the choice only sees what the net has live, so nothing is learned from the future. The code (`nn/practice.py`, `nn/score_sheet.py`) is on the [`training`](https://github.com/Jevzza/conductor/tree/training) branch, with the rest of the training work in progress.

### The scoreboard and the tick list

`nn/scoreboard.py` plays a net through the real live path (`net_director snippet`: the live director and the real player, no sound card) on three held-out missions, three times each with a different seed. It gives each measure (part fits the crowd, silence outside a lull, unjustified moves a minute, moments answered once, plain fades, on-beat, boss at full level) with a 95 % interval. `nn/goal_check.py` turns the measures into the ticks G1 to G9 of [goals.md](goals.md). A tick needs the whole interval on the right side of its line. G10, the maintainer's ear, is never assumed.

### Before a net goes live

A new net is promoted only if it beats the live net on the held-out missions:

1. **Scoreboard compare** (`scoreboard compare <live.pt> <new.pt>`): better on fit and on silence outside a lull, with intervals that do not overlap, and clearly worse on nothing.
2. **G1 to G9** no worse than the live net on the live-path render.
3. **Paired gate** (`nn/gate_compare.py`) as a guard: both nets answer held-out rated moments they never saw. It blocks only when it says the old net is clearly better.
4. **Listening.** The maintainer's ear has the last word: blind A/B clips of the same moment, with the same songs and the same loudness on both sides.

## Commands

```
python -m conductor.nn.rounds plan <pass> --parent <net.pt>      # set up a self-training pass
python -m conductor.nn.rounds run <pass> [--max-rounds 5]        # run its rounds
python -m conductor.nn.rounds status <pass>
python -m conductor.nn.rounds report <pass>                      # promotion verdict; installs nothing
python -m conductor.nn.scoreboard run <net.pt>                   # live-path renders + measures with intervals
python -m conductor.nn.scoreboard compare <old.pt> <new.pt>
python -m conductor.nn.gate_compare guard <old.pt> <new.pt>
python -m conductor.nn.teacher_check all                         # are the teachers fit to teach?
python -m conductor.net_director snippet <recording> [mission] [start_s] [minutes]
python -m conductor.nn.goal_check [snippet.json]                 # print the ticks
python -m conductor.reconstruct rebuild [session]                # rebuild what a session played
```

Trained weights (`models/`) and all data (`cache/`, `review/`, `recordings/`) are git-ignored. The release zip includes the trained Conductor net and no teachers.

## Module map

| Path | What |
|---|---|
| `conductor/app.py` | the main loop: config, graphics card check, game events, mix layer, status for the mod |
| `conductor/net_director.py` | the live director: calm start, decisions every 2 s, downvotes, restart after a failure |
| `conductor/nn/conductor_net.py` | the net, and its self-training run |
| `conductor/nn/gpu_render.py`, `gpu_routes.py` | GPU rendering of candidate moves and the blend styles |
| `conductor/nn/song_prep.py` | per-song data the net reads, made on the player's PC |
| `conductor/nn/rounds.py`, `scoreboard.py`, `goal_check.py`, `teacher_target.py`, `preflight.py` | the training loop and its checks |
| `conductor/routes.py`, `grid.py`, `players.py`, `vocals.py` | rendering and playing the blends |
| `conductor/ai_strip.py` | the overlay's data |
| `conductor/downvotes.py` | the downvote list |
| `conductor/standalone*.py` | the tabletop page |
| `conductor/ingest.py` and the `*_pass.py` files | song processing |
| `conductor/states.py`, `director.py`, `song_roles.py` | training-data tools only: replaying old recordings and mapping old ratings onto the net's data. They no longer play music in the game. |
| `conductor/review_server.py`, `moments.py`, `mark_*.py` | the maintainer's trainer, review and marking pages (not shipped) |
| `mod/` | the Darktide mod (Lua): telemetry bridge, options page, overlay |
| `packaging/` | the drop-in build |
