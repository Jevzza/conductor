<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-light.png">
    <img src="docs/images/logo-dark.png" alt="Conductor logo: a gothic cathedral organ" width="420">
  </picture>
</p>

# Conductor

**An adaptive soundtrack built from your own music.** Conductor plays your playlists in *Warhammer 40,000: Darktide* and steers them with the game. It stays calm while you explore and builds into fights, hordes and bosses, joining songs the way a DJ would: on the beat, layer by layer, so one song's drums carry the next song's melody in.

There's also a **standalone mode** that needs no game. You get a web page with Calm / Tension / Fight / Horde / Boss buttons, made for tabletop sessions.

Needs a graphics card with 8 GB or more (NVIDIA, or AMD on Linux). Without one, the net plays on the processor if it is fast enough; otherwise Conductor stays off and the game's own music plays.

- **Players:** grab the zip from [Releases](../../releases) and follow **[INSTALL.md](INSTALL.md)**. It's a drop-in mod folder with everything inside.
- **Playlists:** mix the intensities: a few calm songs, plenty with build-ups and drops, and some that stay intense. [More on that](INSTALL.md#adding-music).
- **Developers:** read on.

---

## How it works

```
 Darktide ─▶ Lua mod (mod/) ─▶ events.jsonl ─▶ GameState + profile ─▶ Conductor net ─────▶ Player
            music states,                       (scene, combat,        picks the song,      renders the blend,
            enemies, voices                      crowd, health)        blend and levels     ducks under voices
                                                                              ▲
                          your playlist ─▶ ingest: beats, sections, drums/bass/melody, song map ─▶ Library
```

- **Ingest** (`conductor/ingest.py`) runs once per song. It analyses:
  - the beat and downbeat grid ([Beat This](https://github.com/CPJKU/beat_this));
  - song sections ([All-In-One](https://github.com/mir-aidj/all-in-one));
  - drums / bass / vocals / other parts ([Demucs](https://github.com/facebookresearch/demucs));
  - loudness and energy curves, loops, hits and "call-out" sounds.
- **The Conductor net** (`conductor/nn/conductor_net.py`, `conductor/net_director.py`) is the only thing that chooses the music, in missions and in the hub: one small neural network that reads the game's telemetry and the song playing. It picks the next section or song, the blend into it, and how loud the drums, bass and melody are as the fight goes on.
  - It needs a graphics card with 8 GB or more: NVIDIA, or AMD on Linux. On other PCs the net plays on the processor if it is fast enough, otherwise Conductor stays off and the game's own music plays. AMD on Windows is not supported.
  - Before the net has seen 10 seconds of the game, a calm part of a random song plays. A downvote masks the song out and the net picks again. If the net fails, Conductor fades out, the game's music plays, and the net restarts.
  - **It trains itself:** it replays recorded missions, proposes moves, renders them on the GPU, and learns from teacher networks that score them. Then it practises whole missions against one score sheet and keeps what worked. The teachers are used in training only and don't ship.
  - The goals it is checked against are in **[docs/goals.md](docs/goals.md)**. How it all fits together is in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.
- **The AI strip** (`conductor/ai_strip.py`) is an optional overlay at the top of the screen that shows the net's moves: the songs on two decks, the blends, and what it plans next.
- **Routes and joins** (`conductor/routes.py`, `conductor/grid.py`) render the change:
  - cuts, crossfades and DJ-style blends;
  - multi-bar **layered blends** that hand drums, bass and melody across separately, beat-locked;
  - a vocal guard (`conductor/vocals.py`), so two singers never overlap and lyrics are never chopped mid-phrase.
- **Action log:** the live player logs every input it gets, stamped to the audio sample, so any session can be rebuilt bit-exact from the logs. Nothing is recorded.

Nothing in the core is Darktide-specific. A game plugs in with a bridge that writes JSON lines, plus a profile (`profiles/darktide.json`) that maps the game's states to musical intent.

### Bridge protocol (JSON lines, `%TEMP%\conductor_events.jsonl`)

| `k` | fields | meaning |
|---|---|---|
| `hello` | `game, protocol` | bridge (re)started |
| `state` | `group, value` | a music state group changed |
| `param` | `name, value` | a continuous music parameter (throttled) |
| `stinger` | `event` | one-shot music event |
| `user` | `action[, id]` | player input (`downvote`, `undownvote`, playlist actions) |

---

## Running from source

Windows, Python 3.13 and an NVIDIA GPU with 8 GB or more are recommended.

```
python -m venv .venv-ml
.venv-ml\Scripts\pip install -r packaging/runtime/requirements.lock
```

madmom and beat-this have no Windows wheels for Python 3.13. Install them from their git repos.

```
python -m conductor ingest --music "<music folder>"    # analyse a folder (GPU passes run in .venv-ml)
python -m conductor run                                 # play along with the game (settings in config.json)
python -m conductor standalone [--lan]                  # the tabletop page on http://127.0.0.1:8770
python -m conductor watch                               # print live bridge events
python -m conductor downvotes [--remove TEXT]            # list downvoted songs per playlist, or bring songs back
```

Data lives next to the code when run from source: `config.json`, `cache/` and `review/`. All of these are git-ignored.

### Training

The training tools are for the maintainer's own data (recordings, ratings and songs, none of which are in the repo). They are listed here so the loop is reproducible.

```
python -m conductor.review_server m0 "" 8768            # serves review/ ; the trainer is /ab.html
python -m conductor.nn.rounds plan <pass> --parent <net.pt>   # one self-training pass: rollout, train, fit check, scoreboard
python -m conductor.nn.rounds run <pass>
python -m conductor.nn.scoreboard run <net.pt>          # live-path renders on held-out missions, with intervals
python -m conductor.nn.goal_check board <board.json>    # the G1-G9 ticks
```

The rest of the commands are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#commands).

`config.json` can set `train_music` (the folder the trainer draws songs from). It defaults to your playlists.

### Building the drop-in mod

See [packaging/README-build.md](packaging/README-build.md). Running `python packaging/build_dist.py pack` produces the folder and zip that players install.

---

## Layout

| Path | What |
|---|---|
| `conductor/` | the app: ingest, library, the live net director, routes and joins, players (with the action log), the downvote list, the AI strip, trainer back end, standalone |
| `conductor/nn/` | the Conductor net, its GPU renderer and self-training rounds, the teachers (training only), the scoreboard and the goal check |
| `docs/` | architecture, goals and release notes |
| `mod/` | the Darktide mod (Lua, for the Darktide Mod Framework) |
| `profiles/` | game profiles: game music states mapped to intent |
| `review/` | trainer and review pages (served by `conductor.review_server`) |
| `tools/` | research tools for Darktide's own Wwise score. They need your own copy of the game. |
| `packaging/` | drop-in build: boot/first-start installer, Linux launcher, pinned requirements |

---

## Credits

Conductor stands on these open-source projects:

| Project | Used for |
|---|---|
| [Beat This](https://github.com/CPJKU/beat_this) | beat and downbeat tracking |
| [All-In-One](https://github.com/mir-aidj/all-in-one) | song structure / sections |
| [Demucs](https://github.com/facebookresearch/demucs) | splitting songs into drums, bass, vocals and the rest |
| [BS-RoFormer](https://github.com/lucidrains/BS-RoFormer), [bs-roformer-infer](https://github.com/openmirlab/bs-roformer-infer) and the [BS-RoFormer SW weights](https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed) | the cleaner drums and bass of the final split (downloaded on first use) |
| [madmom](https://github.com/CPJKU/madmom) | audio feature extraction. Note that its bundled models are licensed CC BY-NC-SA, non-commercial only. |
| [librosa](https://librosa.org) | analysis |
| [PyTorch](https://pytorch.org) | model inference |
| [spotDL](https://github.com/spotDL/spotify-downloader) | Spotify playlist downloads |
| [yt-dlp](https://github.com/yt-dlp/yt-dlp) | YouTube Music playlist downloads |
| [FFmpeg](https://ffmpeg.org) + [Rubber Band](https://breakfastquay.com/rubberband/) | decoding and time-stretching |
| [Darktide Mod Framework](https://github.com/Darktide-Mod-Framework/Darktide-Mod-Framework) | the in-game mod |

Conductor is a fan project, not affiliated with Fatshark or Games Workshop. It ships no game assets and no music. You bring your own.

## License

[MIT](LICENSE)
